#!/usr/bin/env python3
"""
Depth-sweep experiment: how does QAOA circuit depth p affect Max-Cut solution quality?

For each p = 1..max_p it runs COBYLA from several starting points (one linear-ramp start plus
random starts), keeps the best run, then samples the optimized circuit and records:
  * approximation ratio  = exact expected cut / brute-force optimum
  * P(optimal)           = probability of sampling an optimal cut (8192 shots)
Writes results/depth_sweep.csv and figures/depth_sweep.png.

    python depth_sweep.py                       # defaults reproduce the README table
    python depth_sweep.py --nodes 8 --max-p 5
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qiskit_aer import AerSimulator

import qaoa_maxcut as q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=6)
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--max-p", type=int, default=4)
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--final-shots", type=int, default=8192)
    ap.add_argument("--maxiter", type=int, default=150)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--figures-dir", default="figures")
    a = ap.parse_args()

    graph = q.build_graph(a.nodes, "regular", a.degree, seed=a.seed)
    h_cost = q.cost_hamiltonian(graph)
    c_max, _ = q.brute_force_maxcut(graph)
    baseline = graph.number_of_edges() / 2 / c_max
    backend, rng = AerSimulator(), np.random.default_rng(a.seed)
    print(f"{a.nodes} nodes, {graph.number_of_edges()} edges, optimal cut {c_max:g}, random-guess ratio {baseline:.3f}")

    rows = []
    for p in range(1, a.max_p + 1):
        starts = [q.linear_ramp_init(p)] + [
            np.concatenate([rng.uniform(0, np.pi, p), rng.uniform(0, np.pi / 2, p)]) for _ in range(a.restarts - 1)
        ]
        best = None
        for x0 in starts:
            ev = q.QAOAEvaluator(graph, p, backend, h_cost, a.shots, a.seed)
            res = q.run_cobyla(ev, x0, maxiter=a.maxiter)
            if best is None or res.fun < best[0].fun:
                best = (res, ev)
        res, ev = best
        counts = ev.sample(res.x, a.final_shots)
        p_opt = sum(c for b, c in counts.items() if ev.cut(b) >= c_max - 1e-9) / a.final_shots
        ratio = -ev.exact_energy(res.x) / c_max
        rows.append((p, ratio, p_opt, res.nfev))
        print(f"p={p}: ratio={ratio:.3f}  P(optimal)={p_opt:.3f}  evals={res.nfev}")

    Path(a.results_dir).mkdir(exist_ok=True)
    Path(a.figures_dir).mkdir(exist_ok=True)
    with open(Path(a.results_dir) / "depth_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["p", "approx_ratio", "p_optimal", "evaluations_best_run"])
        w.writerows([(p, f"{r:.4f}", f"{po:.4f}", n) for p, r, po, n in rows])

    ps = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(ps, [r[1] for r in rows], "o-", lw=2.2, label="Approximation ratio")
    ax.plot(ps, [r[2] for r in rows], "s-", lw=2.2, label="P(sampling an optimal cut)")
    ax.axhline(1.0, color="green", ls="--", label="Exact optimum")
    ax.axhline(baseline, color="red", ls=":", label="Random guessing")
    ax.set_xticks(ps); ax.set_xlabel("Circuit depth p"); ax.set_ylim(0.3, 1.05)
    ax.set_title(f"QAOA depth sweep ({a.nodes}-node {a.degree}-regular graph, COBYLA)")
    ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(Path(a.figures_dir) / "depth_sweep.png", dpi=150)


if __name__ == "__main__":
    main()
