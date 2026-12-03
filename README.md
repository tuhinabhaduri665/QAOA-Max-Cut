# QAOA for Max-Cut with Qiskit

A research-style implementation of the **Quantum Approximate Optimization Algorithm (QAOA)** for the **Max-Cut** problem, built with Qiskit and Qiskit Aer. It studies one question:

> How does increasing the QAOA circuit depth *p* affect solution quality on small Max-Cut instances, and how does it compare with the exact classical optimum?

**[Live demo: interactive QAOA Max-Cut Lab](https://tuhinabhaduri665.github.io/QAOA-Max-Cut/)** (runs in your browser, no install)

## Contents

- [Problem and formulation](#problem-and-formulation)
- [Method](#method)
- [Results](#results)
- [Reproduce](#reproduce)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Future work](#future-work)
- [References](#references)

## Problem and formulation

**Max-Cut.** Given a graph, split the nodes into two sets so that the number (or total weight) of edges between the sets is as large as possible. It is NP-hard, and each edge maps naturally to a two-qubit Ising term.

For a bitstring *x* with *z<sub>i</sub> = (−1)<sup>x<sub>i</sub></sup>*, the cut value is

```
C(x) = Σ_(i,j)∈E  w_ij (1 − z_i z_j) / 2
```

**Cost Hamiltonian (as implemented).** The code *minimizes*, so it uses the negative of the cut:

```
H_C = Σ_(i,j)∈E (w_ij / 2) Z_i Z_j  −  Σ_(i,j)∈E w_ij / 2        ⇒   ⟨H_C⟩ = −⟨cut⟩
```

**Mixer Hamiltonian.** `H_B = Σ_i X_i`.

**QAOA state** for depth *p* and angles *(γ, β)*:

```
|γ, β⟩ = Π_{l=1..p}  e^(−i β_l H_B) e^(−i γ_l H_C)  |+⟩^⊗n
```

Gate mapping: `e^(−iγH_C)` becomes `RZZ(γ·w_ij)` on every edge (up to a global phase), and `e^(−iβH_B)` becomes `RX(2β)` on every qubit.

## Method

- **Circuit:** Hadamards, then *p* alternating cost and mixer layers, then measurement (`build_qaoa_circuit`).
- **Simulation:** `QAOAEvaluator` transpiles the circuit once, binds angles on every call and samples on `AerSimulator` (2048 shots per evaluation, fixed seed so the objective is deterministic).
- **Optimizers:** COBYLA (SciPy) and **SPSA** (implemented from scratch with an auto-calibrated step size).
- **Initialization:** each run starts from one *linear-ramp* point (γ rising, β falling across layers) plus random points; the best run is kept. Identical starts are used for every optimizer.
- **Validation:** the hand-built circuit is checked against Qiskit's `QAOAAnsatz` built from the same Hamiltonians (energies agree to 1e-8), and every result is compared with a brute-force exact optimum.
- **Bitstrings** use Qiskit's little-endian order (the rightmost bit is qubit 0).

![QAOA circuit](figures/circuit.png)

## Results

Instance: 6-node 3-regular graph (9 edges), exact optimal cut = 7. Random guessing achieves an approximation ratio of 0.643.

### Optimizer comparison at p = 2

| Optimizer | Approximation ratio | P(optimal cut) | Evaluations |
|-----------|--------------------:|---------------:|------------:|
| COBYLA    | 0.906 | 0.588 | 57  |
| SPSA      | 0.913 | 0.703 | 111 |

![Convergence](figures/convergence.png)
![Top measurement outcomes](figures/histogram_spsa.png)

Optimal cuts appear in complementary pairs (swapping the two colours leaves the cut unchanged).

### Depth sweep, p = 1 to 4 (COBYLA, best of 3 starts)

| p | Approximation ratio | P(optimal cut) |
|--:|--------------------:|---------------:|
| 1 | 0.848 | 40.6% |
| 2 | 0.923 | 75.3% |
| 3 | 0.979 | 89.4% |
| 4 | 0.972 | 91.6% |

Solution quality rises sharply with depth and then saturates. The small dip in the ratio at p = 4, while P(optimal) still increases, is an optimizer effect (a local minimum): a deeper QAOA cannot be worse at its true optimum. Raw numbers are in [`results/depth_sweep.csv`](results/depth_sweep.csv).

![Depth sweep](figures/depth_sweep.png)

### p = 1 landscape

![p=1 landscape](figures/landscape_p1.png)

The bright basins are good *(γ, β)* angles. This structure explains why local optimizers work and why they sometimes get trapped.

## Reproduce

```bash
git clone https://github.com/tuhinabhaduri665/QAOA-Max-Cut.git
cd QAOA-Max-Cut
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python qaoa_maxcut.py                       # optimizer comparison, figures in qaoa_output/
python qaoa_maxcut.py --nodes 8 --p 3 --weighted
python qaoa_maxcut.py --p 1 --landscape     # also draws the p=1 landscape
python depth_sweep.py                       # regenerates results/depth_sweep.csv and the sweep figure
pytest -q                                   # unit tests
```

Tested with Qiskit 2.6 and Qiskit Aer 0.18. All randomness is seeded (`--seed`, default 42).

## Repository structure

```
QAOA-Max-Cut/
├── qaoa_maxcut.py        # graph, Hamiltonians, circuit, evaluator, COBYLA/SPSA, analysis
├── depth_sweep.py        # depth experiment (p = 1..4) -> CSV + figure
├── tests/test_qaoa.py    # brute force, Hamiltonian spectrum, QAOAAnsatz check
├── docs/index.html       # interactive browser lab (served by GitHub Pages)
├── results/depth_sweep.csv
├── figures/
├── requirements.txt
└── LICENSE
```

## Limitations

- Noiseless simulation only; no hardware noise or error mitigation.
- One graph and one seed for the depth study, so trends are indicative, not conclusive. Averaging over many graphs and seeds is needed for stronger claims.
- COBYLA and SPSA hyperparameters are not tuned; SPSA in particular was weaker on weighted graphs.
- Brute force and statevector simulation limit sizes to roughly 20 qubits.
- This is a learning and evaluation project, not a demonstration of quantum advantage.

## Future work

- Shot-count sensitivity study and noise models.
- Statistics over many random graphs, with error bars.
- Warm-starting depth *p* from the *p − 1* solution.
- Running small instances on IBM Quantum hardware with error mitigation.

## References

1. E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate Optimization Algorithm*, arXiv:1411.4028 (2014).
2. M. X. Goemans, D. P. Williamson, *Improved approximation algorithms for maximum cut and satisfiability problems using semidefinite programming*, J. ACM 42 (1995).
3. Qiskit documentation: <https://quantum.cloud.ibm.com/docs>

## Author

Tuhina Bhaduri · [LinkedIn](https://www.linkedin.com/in/tuhina-bhaduri/) · bhadurituhina@gmail.com · MIT License
