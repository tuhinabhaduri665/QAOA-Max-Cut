#!/usr/bin/env python3
"""
QAOA-Based Combinatorial Optimization with Qiskit  (Max-Cut)
=============================================================

Pipeline
--------
 1. Build the problem graph and the cost Hamiltonian   -> build_graph, cost_hamiltonian
 2. Define the mixer Hamiltonian                       -> mixer_hamiltonian
 3. Construct the parameterized QAOA circuit           -> build_qaoa_circuit
 4. Simulate with Qiskit Aer                           -> QAOAEvaluator
 5. Optimize the parameters (COBYLA, SPSA)             -> run_cobyla, run_spsa
 6. Measure and analyze the results                    -> analyze, plot_*

Conventions
-----------
* Max-Cut:  C(x) = sum_{(i,j) in E} w_ij * (1 - z_i z_j) / 2,   z = (-1)^x
* We *minimize*  H_C = sum_{(i,j)} (w_ij / 2) Z_i Z_j  -  sum_{(i,j)} w_ij / 2,
  so every eigenvalue of H_C equals  -C(x)  and  <H_C> = -<cut>.
* QAOA state:  |gamma, beta> = prod_l [ e^{-i beta_l H_B} e^{-i gamma_l H_C} ] |+>^n
* Qiskit is little-endian: in a bitstring such as "0110", the RIGHTMOST
  character is qubit 0.  All user-facing bitstrings use that Qiskit order.
* Parameter vector layout used by the optimizers:  [gamma_0..gamma_{p-1}, beta_0..beta_{p-1}]

Usage
-----
    pip install -r requirements.txt
    python qaoa_maxcut.py                                  # defaults: 6-node 3-regular graph, p=2
    python qaoa_maxcut.py --nodes 8 --p 3 --weighted --maxiter 150
    python qaoa_maxcut.py --graph erdos --edge-prob 0.5 --nodes 7
    python qaoa_maxcut.py --p 1 --landscape                # also draw the p=1 energy landscape
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator


# =============================================================================
# 1. PROBLEM GRAPH + CLASSICAL REFERENCE
# =============================================================================
def build_graph(
    n_nodes: int = 6,
    kind: str = "regular",
    degree: int = 3,
    edge_prob: float = 0.5,
    weighted: bool = False,
    seed: int = 7,
) -> nx.Graph:
    """Create a Max-Cut instance. Nodes are labelled 0..n-1 (= qubit indices)."""
    rng = np.random.default_rng(seed)
    if kind == "regular":
        graph = nx.random_regular_graph(degree, n_nodes, seed=seed)
    elif kind == "erdos":
        graph = nx.gnp_random_graph(n_nodes, edge_prob, seed=seed)
    elif kind == "ring":
        graph = nx.cycle_graph(n_nodes)
    else:
        raise ValueError(f"Unknown graph kind: {kind!r}")

    if graph.number_of_edges() == 0:
        raise ValueError("Graph has no edges - increase --edge-prob or --nodes.")

    for u, v in graph.edges:
        graph[u][v]["weight"] = float(rng.integers(1, 6)) if weighted else 1.0
    return graph


def cut_value(bitstring: str, graph: nx.Graph) -> float:
    """Cut value of a Qiskit-ordered bitstring (rightmost char = qubit 0)."""
    n = graph.number_of_nodes()
    return sum(
        w for u, v, w in graph.edges(data="weight") if bitstring[n - 1 - u] != bitstring[n - 1 - v]
    )


def brute_force_maxcut(graph: nx.Graph) -> tuple[float, list[str]]:
    """Exact classical optimum by enumeration (fine up to ~22 nodes)."""
    n = graph.number_of_nodes()
    if n > 22:
        raise ValueError("Brute force is only intended for n <= 22.")
    idx = np.arange(2**n, dtype=np.uint32)
    cuts = np.zeros(idx.size)
    for u, v, w in graph.edges(data="weight"):
        cuts += w * (((idx >> u) ^ (idx >> v)) & 1)
    best = cuts.max()
    optimal = [format(int(k), f"0{n}b") for k in np.flatnonzero(np.isclose(cuts, best))]
    return float(best), optimal


# =============================================================================
# 2. COST + MIXER HAMILTONIANS
# =============================================================================
def cost_hamiltonian(graph: nx.Graph) -> SparsePauliOp:
    """H_C = sum_{(i,j)} (w_ij/2) Z_i Z_j - sum w_ij/2   (eigenvalue = -cut value)."""
    n = graph.number_of_nodes()
    zz_terms = [("ZZ", [u, v], 0.5 * w) for u, v, w in graph.edges(data="weight")]
    total_w = sum(w for _, _, w in graph.edges(data="weight"))
    zz = SparsePauliOp.from_sparse_list(zz_terms, num_qubits=n)
    const = SparsePauliOp.from_list([("I" * n, -0.5 * total_w)])
    return (zz + const).simplify()


def mixer_hamiltonian(n_qubits: int) -> SparsePauliOp:
    """H_B = sum_i X_i  (the standard transverse-field mixer)."""
    return SparsePauliOp.from_sparse_list(
        [("X", [i], 1.0) for i in range(n_qubits)], num_qubits=n_qubits
    )


# =============================================================================
# 3. PARAMETERIZED QAOA CIRCUIT
# =============================================================================
def build_qaoa_circuit(graph: nx.Graph, p: int):
    """
    |+>^n  followed by p alternating layers of
        U_C(gamma) = prod_{(i,j)} RZZ(gamma * w_ij)   (= e^{-i gamma H_C} up to global phase)
        U_B(beta)  = prod_i       RX(2 * beta)        (= e^{-i beta H_B})
    Returns (circuit WITHOUT measurements, gamma vector, beta vector).
    """
    n = graph.number_of_nodes()
    gammas = ParameterVector("gamma", p)
    betas = ParameterVector("beta", p)

    qc = QuantumCircuit(n, name=f"QAOA_p{p}")
    qc.h(range(n))
    for layer in range(p):
        qc.barrier()
        for u, v, w in graph.edges(data="weight"):
            qc.rzz(gammas[layer] * w, u, v)
        qc.barrier()
        qc.rx(2 * betas[layer], range(n))
    return qc, gammas, betas


# =============================================================================
# 4. SIMULATION WITH QISKIT AER
# =============================================================================
class QAOAEvaluator:
    """
    Callable objective for the optimizers.

    __call__(params) -> <H_C> = -(expected cut) estimated from `shots` Aer samples.
    The circuit is transpiled ONCE; parameters are bound on every call.
    A fixed `seed` makes the sampler deterministic, which helps COBYLA a lot
    (otherwise shot noise looks like a rugged landscape).
    """

    def __init__(self, graph, p, backend, h_cost, shots=2048, seed=None):
        self.graph, self.p, self.backend = graph, p, backend
        self.h_cost, self.shots, self.seed = h_cost, shots, seed
        self.circuit, self.gammas, self.betas = build_qaoa_circuit(graph, p)

        measured = self.circuit.copy()
        measured.measure_all()
        self.isa_circuit = transpile(measured, backend, optimization_level=1, seed_transpiler=seed)

        self._cut_cache: dict[str, float] = {}
        self.history: list[float] = []  # <H_C> after every function evaluation

    # ---- helpers -----------------------------------------------------------
    def _binding(self, params):
        params = np.asarray(params, dtype=float)
        return dict(zip(list(self.gammas) + list(self.betas), params))

    def cut(self, bitstring: str) -> float:
        if bitstring not in self._cut_cache:
            self._cut_cache[bitstring] = cut_value(bitstring, self.graph)
        return self._cut_cache[bitstring]

    def expected_cut(self, counts: dict[str, int]) -> float:
        total = sum(counts.values())
        return sum(c * self.cut(b) for b, c in counts.items()) / total

    # ---- simulation --------------------------------------------------------
    def sample(self, params, shots: int | None = None) -> dict[str, int]:
        bound = self.isa_circuit.assign_parameters(self._binding(params))
        kwargs = {"shots": shots or self.shots}
        if self.seed is not None:
            kwargs["seed_simulator"] = self.seed
        return self.backend.run(bound, **kwargs).result().get_counts()

    def exact_energy(self, params) -> float:
        """Noise-free <H_C> from the exact statevector (for validation only)."""
        bound = self.circuit.assign_parameters(self._binding(params))
        return float(Statevector(bound).expectation_value(self.h_cost).real)

    def __call__(self, params) -> float:
        energy = -self.expected_cut(self.sample(params))
        self.history.append(energy)
        return energy


# =============================================================================
# 5. CLASSICAL OPTIMIZERS  (COBYLA via SciPy, SPSA implemented here)
# =============================================================================
@dataclass
class OptResult:
    name: str
    x: np.ndarray
    fun: float
    nfev: int
    runtime: float
    history: list[float] = field(default_factory=list)


def run_cobyla(objective: QAOAEvaluator, x0, maxiter: int = 100) -> OptResult:
    t0 = time.perf_counter()
    res = minimize(objective, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.4})
    return OptResult("COBYLA", res.x, float(res.fun), len(objective.history),
                     time.perf_counter() - t0, list(objective.history))


def run_spsa(
    objective: QAOAEvaluator,
    x0,
    maxiter: int = 50,
    seed: int | None = None,
    c: float = 0.15,
    alpha: float = 0.602,
    decay_c: float = 0.101,
    target_step: float = 0.15,
) -> OptResult:
    """
    Simultaneous Perturbation Stochastic Approximation.
    Uses only 2 evaluations per iteration regardless of the number of parameters.
        a_k = a / (k + 1 + A)^alpha ,   c_k = c / (k + 1)^decay_c
    `a` is auto-calibrated so the first update has size ~ target_step.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=float).copy()
    A = 0.1 * maxiter

    def grad_estimate(point, ck):
        delta = rng.choice([-1.0, 1.0], size=point.size)
        return (objective(point + ck * delta) - objective(point - ck * delta)) / (2 * ck * delta)

    # calibrate the learning-rate numerator `a`
    mean_grad = np.mean([np.abs(grad_estimate(x, c)).mean() for _ in range(5)])
    a = target_step * (A + 1) ** alpha / max(mean_grad, 1e-8)

    for k in range(maxiter):
        a_k = a / (k + 1 + A) ** alpha
        c_k = c / (k + 1) ** decay_c
        x = x - a_k * grad_estimate(x, c_k)

    final = objective(x)
    return OptResult("SPSA", x, float(final), len(objective.history),
                     time.perf_counter() - t0, list(objective.history))


def linear_ramp_init(p: int, scale: float = 1.0, dt: float = 0.75) -> np.ndarray:
    """Annealing-inspired start: gamma ramps up and beta ramps down across the p layers."""
    frac = (np.arange(p) + 0.5) / p
    return np.concatenate([frac * dt * scale, (1 - frac) * dt])


OPTIMIZERS = {"cobyla": run_cobyla, "spsa": run_spsa}


# =============================================================================
# 6. MEASURE + ANALYZE
# =============================================================================
def analyze(graph, evaluator, opt: OptResult, c_max: float, optimal_set: list[str], final_shots: int):
    """Sample the optimized circuit with many shots and compute quality metrics."""
    counts = evaluator.sample(opt.x, shots=final_shots)
    probs = {b: c / final_shots for b, c in counts.items()}

    exp_cut = evaluator.expected_cut(counts)
    exact_cut = -evaluator.exact_energy(opt.x)
    best_bs = max(counts, key=evaluator.cut)
    p_opt = sum(pr for b, pr in probs.items() if evaluator.cut(b) >= c_max - 1e-9)
    random_baseline = sum(w for _, _, w in graph.edges(data="weight")) / 2

    metrics = {
        "optimizer": opt.name,
        "expected_cut_sampled": exp_cut,
        "expected_cut_exact": exact_cut,
        "approx_ratio": exp_cut / c_max,
        "random_guess_ratio": random_baseline / c_max,
        "best_sampled_bitstring": best_bs,
        "best_sampled_cut": evaluator.cut(best_bs),
        "p_optimal": p_opt,
        "uniform_p_optimal": len(optimal_set) / 2**graph.number_of_nodes(),
        "nfev": opt.nfev,
        "runtime_s": opt.runtime,
    }
    return metrics, counts


def print_report(metrics, counts, evaluator, c_max, optimal_set, top_k=8):
    m = metrics
    print(f"\n--- {m['optimizer']} " + "-" * 50)
    print(f"  function evaluations      : {m['nfev']}   ({m['runtime_s']:.1f} s)")
    print(f"  expected cut (sampled)    : {m['expected_cut_sampled']:.3f}   (exact: {m['expected_cut_exact']:.3f})")
    print(f"  approximation ratio       : {m['approx_ratio']:.3f}   (random guessing: {m['random_guess_ratio']:.3f})")
    print(f"  best sampled cut          : {m['best_sampled_cut']:.1f} / {c_max:.1f}  ({m['best_sampled_bitstring']})")
    print(f"  P(sample an optimal cut)  : {m['p_optimal']:.3f}   (uniform: {m['uniform_p_optimal']:.3f})")
    total = sum(counts.values())
    print(f"  top {top_k} outcomes:")
    for b, c in sorted(counts.items(), key=lambda kv: -kv[1])[:top_k]:
        star = "  <- optimal" if b in optimal_set else ""
        print(f"     {b}  prob={c / total:.3f}  cut={evaluator.cut(b):.1f}{star}")


# ----------------------------------------------------------------------------- plots
def plot_convergence(results: dict[str, OptResult], c_max: float, path: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, res in results.items():
        cuts = -np.array(res.history)
        line, = ax.plot(cuts, alpha=0.25, lw=1)
        ax.plot(np.maximum.accumulate(cuts), color=line.get_color(), lw=2, label=f"{name} (running best)")
    ax.axhline(c_max, color="green", ls="--", label=f"optimal cut = {c_max:g}")
    ax.set_xlabel("objective evaluation (each = one batch of shots)")
    ax.set_ylabel("expected cut value")
    ax.set_title("QAOA parameter optimization")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_histogram(counts, evaluator, optimal_set, name, path: Path, top_k=16):
    total = sum(counts.values())
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top_k]
    labels = [b for b, _ in items]
    probs = [c / total for _, c in items]
    colors = ["tab:green" if b in optimal_set else "tab:blue" for b in labels]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(range(len(labels)), probs, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{b}\n(cut {evaluator.cut(b):g})" for b in labels], rotation=60, fontsize=8)
    ax.set_ylabel("probability")
    ax.set_title(f"{name}: top {top_k} measurement outcomes (green = optimal cut)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cut(graph, bitstring, path: Path, title: str):
    n = graph.number_of_nodes()
    side = {i: bitstring[n - 1 - i] for i in range(n)}
    pos = nx.circular_layout(graph)
    colors = ["tab:orange" if side[i] == "1" else "tab:blue" for i in graph.nodes]
    cut_edges = [(u, v) for u, v in graph.edges if side[u] != side[v]]
    kept_edges = [(u, v) for u, v in graph.edges if side[u] == side[v]]

    fig, ax = plt.subplots(figsize=(5, 5))
    nx.draw_networkx_nodes(graph, pos, node_color=colors, node_size=600, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_color="white", ax=ax)
    nx.draw_networkx_edges(graph, pos, edgelist=kept_edges, edge_color="gray", ax=ax)
    nx.draw_networkx_edges(graph, pos, edgelist=cut_edges, edge_color="red", style="dashed", width=2, ax=ax)
    if any(w != 1.0 for *_, w in graph.edges(data="weight")):
        labels = {(u, v): f"{w:g}" for u, v, w in graph.edges(data="weight")}
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=labels, font_size=8, ax=ax)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_landscape(evaluator: QAOAEvaluator, c_max: float, path: Path, grid=30):
    """Exact p=1 energy landscape: expected cut as a function of (gamma, beta)."""
    gs = np.linspace(0, 2 * np.pi, grid)
    bs = np.linspace(0, np.pi, grid)
    z = np.array([[-evaluator.exact_energy([g, b]) for g in gs] for b in bs])

    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.pcolormesh(gs, bs, z, shading="auto", cmap="viridis")
    fig.colorbar(im, label=f"expected cut (max possible = {c_max:g})")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$\beta$")
    ax.set_title("p = 1 QAOA landscape (exact)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sanity_check_against_qiskit(h_cost, h_mixer, evaluator, p):
    """Our hand-built circuit must agree with Qiskit's QAOAAnsatz built from the same Hamiltonians."""
    ansatz = QAOAAnsatz(cost_operator=h_cost, reps=p, mixer_operator=h_mixer).decompose(reps=3)
    rng = np.random.default_rng(0)
    gam, bet = rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)
    # QAOAAnsatz parameter order is [beta_0..beta_{p-1}, gamma_0..gamma_{p-1}]
    bound = ansatz.assign_parameters(np.concatenate([bet, gam]))
    e_ref = float(Statevector(bound).expectation_value(h_cost).real)
    e_ours = evaluator.exact_energy(np.concatenate([gam, bet]))
    ok = np.isclose(e_ref, e_ours, atol=1e-8)
    print(f"[check] manual circuit vs QAOAAnsatz: {e_ours:.6f} vs {e_ref:.6f} -> {'OK' if ok else 'MISMATCH'}")
    return ok


# =============================================================================
# MAIN
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="QAOA for Max-Cut with Qiskit + Aer")
    ap.add_argument("--nodes", type=int, default=6)
    ap.add_argument("--graph", choices=["regular", "erdos", "ring"], default="regular")
    ap.add_argument("--degree", type=int, default=3, help="degree for --graph regular")
    ap.add_argument("--edge-prob", type=float, default=0.5, help="edge probability for --graph erdos")
    ap.add_argument("--weighted", action="store_true", help="random integer edge weights 1..5")
    ap.add_argument("--p", type=int, default=2, help="number of QAOA layers")
    ap.add_argument("--shots", type=int, default=2048, help="shots per objective evaluation")
    ap.add_argument("--final-shots", type=int, default=8192, help="shots for the final analysis")
    ap.add_argument("--maxiter", type=int, default=100, help="COBYLA iterations (SPSA gets half: 2 evals/iter)")
    ap.add_argument("--optimizers", nargs="+", choices=list(OPTIMIZERS), default=["cobyla", "spsa"])
    ap.add_argument("--restarts", type=int, default=3, help="random initial points per optimizer (best run is kept)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default="qaoa_output")
    ap.add_argument("--landscape", action="store_true", help="plot the exact p=1 landscape (needs --p 1)")
    return ap.parse_args()


def main():
    args = parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. problem + Hamiltonians ------------------------------------------
    graph = build_graph(args.nodes, args.graph, args.degree, args.edge_prob, args.weighted, args.seed)
    n = graph.number_of_nodes()
    h_cost, h_mixer = cost_hamiltonian(graph), mixer_hamiltonian(n)
    c_max, optimal_set = brute_force_maxcut(graph)

    print(f"Graph: {n} nodes, {graph.number_of_edges()} edges, weighted={args.weighted}")
    print(f"Classical optimum (brute force): cut = {c_max:g}, {len(optimal_set)} optimal bitstrings")
    print(f"\nCost Hamiltonian H_C:\n{h_cost}")
    print(f"\nMixer Hamiltonian H_B:\n{h_mixer}")

    # ---- 2/3. circuit + Aer backend -----------------------------------------
    backend = AerSimulator()
    circuit, *_ = build_qaoa_circuit(graph, args.p)
    print(f"\nQAOA circuit (p={args.p}): depth={circuit.depth()}, ops={dict(circuit.count_ops())}")
    try:
        circuit.draw("mpl", filename=str(out / "circuit.png"))
    except Exception:  # pylatexenc missing, etc.
        print(circuit.draw("text"))

    probe = QAOAEvaluator(graph, args.p, backend, h_cost, args.shots, args.seed)
    sanity_check_against_qiskit(h_cost, h_mixer, probe, args.p)

    # ---- 4. optimize (best of several random starts) -------------------------
    print("\nOptimizing...")
    # Starting points (identical for every optimizer -> fair comparison):
    #   restart 1   : linear-ramp ("annealing-inspired") schedule, gamma rising / beta falling
    #   restart 2.. : random points
    # gamma multiplies the edge weights inside the RZZ gates, so its scale is divided by the
    # weights; otherwise weighted instances start on a very oscillatory landscape.
    rng = np.random.default_rng(args.seed)
    weights = [w for _, _, w in graph.edges(data="weight")]
    starts = [linear_ramp_init(args.p, scale=1 / np.mean(weights))]
    for _ in range(args.restarts - 1):
        starts.append(np.concatenate([rng.uniform(0, np.pi / max(weights), args.p),
                                      rng.uniform(0, np.pi / 2, args.p)]))

    results, evaluators = {}, {}
    for name in args.optimizers:
        best_res, best_ev = None, None
        for r, x0 in enumerate(starts):
            ev = QAOAEvaluator(graph, args.p, backend, h_cost, args.shots, args.seed)
            if name == "cobyla":
                res = run_cobyla(ev, x0, maxiter=args.maxiter)
            else:  # SPSA uses 2 evaluations per iteration -> half the iterations for an equal budget
                res = run_spsa(ev, x0, maxiter=max(args.maxiter // 2, 1), seed=args.seed + r)
            print(f"  {res.name:<7} restart {r + 1}/{args.restarts}: final <H_C> = {res.fun:+.3f}  ({res.nfev} evals)")
            if best_res is None or res.fun < best_res.fun:
                best_res, best_ev = res, ev
        results[best_res.name], evaluators[best_res.name] = best_res, best_ev

    # ---- 5. measure + analyze -------------------------------------------------
    all_metrics = []
    for name, res in results.items():
        ev = evaluators[name]
        metrics, counts = analyze(graph, ev, res, c_max, optimal_set, args.final_shots)
        print_report(metrics, counts, ev, c_max, optimal_set)
        print(f"  optimal params            : gamma={np.round(res.x[:args.p], 3)}  beta={np.round(res.x[args.p:], 3)}")
        plot_histogram(counts, ev, optimal_set, name, out / f"histogram_{name.lower()}.png")
        plot_cut(graph, metrics["best_sampled_bitstring"], out / f"best_cut_{name.lower()}.png",
                 f"{name}: best sampled cut = {metrics['best_sampled_cut']:g} / {c_max:g}")
        all_metrics.append(metrics)

    plot_convergence(results, c_max, out / "convergence.png")

    if args.landscape:
        if args.p == 1:
            plot_landscape(probe, c_max, out / "landscape_p1.png")
        else:
            print("\n[skip] --landscape only works with --p 1")

    # ---- summary ----------------------------------------------------------------
    print("\n=== SUMMARY " + "=" * 50)
    print(f"{'optimizer':<10}{'approx ratio':>14}{'P(optimal)':>13}{'best cut':>11}{'evals':>8}{'time [s]':>10}")
    for m in all_metrics:
        print(f"{m['optimizer']:<10}{m['approx_ratio']:>14.3f}{m['p_optimal']:>13.3f}"
              f"{m['best_sampled_cut']:>11.1f}{m['nfev']:>8d}{m['runtime_s']:>10.1f}")
    print(f"\nFigures saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
