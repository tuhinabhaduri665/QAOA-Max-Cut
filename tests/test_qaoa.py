"""Run with:  pytest -q"""
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qaoa_maxcut as q


def roadmap_graph():
    g = nx.Graph([(0, 1), (0, 2), (0, 3), (2, 3), (1, 3)])
    for u, v in g.edges:
        g[u][v]["weight"] = 1.0
    return g


def test_brute_force_matches_roadmap_example():
    best, optimal = q.brute_force_maxcut(roadmap_graph())
    assert best == 4.0 and set(optimal) == {"0110", "1001"}


def test_hamiltonian_eigenvalues_equal_minus_cut():
    g = roadmap_graph()
    diag = np.diag(q.cost_hamiltonian(g).to_matrix()).real
    for k in range(2 ** g.number_of_nodes()):
        assert np.isclose(diag[k], -q.cut_value(format(k, "04b"), g))


def test_circuit_matches_qiskit_qaoa_ansatz():
    g, p = roadmap_graph(), 2
    h_c, h_b = q.cost_hamiltonian(g), q.mixer_hamiltonian(4)
    ev = q.QAOAEvaluator(g, p, AerSimulator(), h_c, shots=256, seed=1)
    gam, bet = np.array([0.7, 1.1]), np.array([0.3, 0.9])
    ansatz = QAOAAnsatz(cost_operator=h_c, reps=p, mixer_operator=h_b).decompose(reps=3)
    ref = Statevector(ansatz.assign_parameters(np.concatenate([bet, gam]))).expectation_value(h_c).real
    assert np.isclose(ev.exact_energy(np.concatenate([gam, bet])), ref, atol=1e-8)


def test_zero_angles_give_random_guessing():
    g = roadmap_graph()
    ev = q.QAOAEvaluator(g, 1, AerSimulator(), q.cost_hamiltonian(g), shots=256, seed=1)
    assert np.isclose(-ev.exact_energy([0.0, 0.0]), g.number_of_edges() / 2)
