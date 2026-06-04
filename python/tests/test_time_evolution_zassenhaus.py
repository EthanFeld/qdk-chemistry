"""Tests for Zassenhaus Hamiltonian unitary builder."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

from qdk_chemistry.algorithms import create, registry
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution.zassenhaus import Zassenhaus
from qdk_chemistry.data import (
    FlatPartition,
    LatticeGraph,
    MajoranaMapping,
    QubitHamiltonian,
    Structure,
    UnitaryRepresentation,
)
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import PauliProductFormulaContainer
from qdk_chemistry.utils.pauli_matrix import pauli_to_dense_matrix
from qdk_chemistry.utils.model_hamiltonians import create_heisenberg_hamiltonian

from .reference_tolerances import float_comparison_absolute_tolerance, float_comparison_relative_tolerance


def _term_to_label(term, num_qubits: int) -> str:
    chars = ["I"] * num_qubits
    for qubit_index, pauli_op in term.pauli_term.items():
        chars[num_qubits - 1 - qubit_index] = pauli_op
    return "".join(chars)


def _container_to_matrix(container: PauliProductFormulaContainer) -> np.ndarray:
    u = np.eye(2**container.num_qubits, dtype=complex)
    for term in container.step_terms:
        label = _term_to_label(term, container.num_qubits)
        pauli = pauli_to_dense_matrix([label], np.array([1.0], dtype=complex))
        u = scipy.linalg.expm(-1j * term.angle * pauli) @ u
    return np.linalg.matrix_power(u, container.step_reps)


def _builder_matrix(builder: Zassenhaus, hamiltonian: QubitHamiltonian) -> np.ndarray:
    unitary = builder.run(hamiltonian)
    assert isinstance(unitary, UnitaryRepresentation)
    container = unitary.get_container()
    assert isinstance(container, PauliProductFormulaContainer)
    return _container_to_matrix(container)


def _exact_matrix(hamiltonian: QubitHamiltonian, time: float) -> np.ndarray:
    return scipy.linalg.expm(-1j * time * hamiltonian.to_matrix())


def _fit_slope(hamiltonian: QubitHamiltonian, order: int) -> float:
    times = np.logspace(-3, -1, 8)
    errors: list[float] = []
    for time in times:
        builder = Zassenhaus(order=order, num_divisions=1, time=float(time))
        errors.append(np.linalg.norm(_builder_matrix(builder, hamiltonian) - _exact_matrix(hamiltonian, time), ord=2))

    # Higher-order formulas can hit floating-point floor at the smallest times,
    # which biases the log-log fit downward. Fit only the non-saturated points.
    fit_mask = np.asarray(errors) > 1e-12
    if np.count_nonzero(fit_mask) >= 4:
        fit_times = times[fit_mask]
        fit_errors = np.asarray(errors)[fit_mask]
    else:
        fit_times = times
        fit_errors = np.asarray(errors)
    return float(np.polyfit(np.log(fit_times), np.log(fit_errors), 1)[0])


def _four_site_heisenberg() -> QubitHamiltonian:
    pauli_strings = [
        "IIXX",
        "IXXI",
        "XXII",
        "IIYY",
        "IYYI",
        "YYII",
        "IIZZ",
        "IZZI",
        "ZZII",
    ]
    return QubitHamiltonian(pauli_strings=pauli_strings, coefficients=np.ones(len(pauli_strings)))


class TestZassenhaus:
    """Tests for the Zassenhaus builder."""

    def test_name_and_type_name(self):
        builder = Zassenhaus()
        assert builder.name() == "zassenhaus"
        assert builder.type_name() == "hamiltonian_unitary_builder"

    def test_registry_wiring(self):
        available = registry.available("hamiltonian_unitary_builder")
        assert "zassenhaus" in available

        builder = create("hamiltonian_unitary_builder", "zassenhaus")
        assert isinstance(builder, Zassenhaus)

    @pytest.mark.parametrize(
        ("power_strategy", "expected_reps", "expected_angle"),
        [
            ("repeat", 12, 0.1),
            ("rescale", 4, 0.3),
        ],
    )
    def test_power_handling(self, power_strategy: str, expected_reps: int, expected_angle: float):
        hamiltonian = QubitHamiltonian(pauli_strings=["Z"], coefficients=np.array([2.0]))
        builder = Zassenhaus(
            order=4,
            num_divisions=4,
            time=0.2,
            power=3,
            power_strategy=power_strategy,
        )
        container = builder.run(hamiltonian).get_container()

        assert isinstance(container, PauliProductFormulaContainer)
        assert container.step_reps == expected_reps
        assert len(container.step_terms) == 1
        assert np.isclose(
            container.step_terms[0].angle,
            expected_angle,
            atol=float_comparison_absolute_tolerance,
            rtol=float_comparison_relative_tolerance,
        )

    def test_single_term_is_exact(self):
        hamiltonian = QubitHamiltonian(pauli_strings=["XZ"], coefficients=np.array([0.37]))
        builder = Zassenhaus(order=4, num_divisions=1, time=0.19)
        approx = _builder_matrix(builder, hamiltonian)
        exact = _exact_matrix(hamiltonian, 0.19)
        assert np.linalg.norm(approx - exact, ord=2) < 1e-12

    def test_commuting_head_rest_has_no_corrections(self):
        hamiltonian = QubitHamiltonian(pauli_strings=["ZI", "IZ"], coefficients=np.array([1.25, -0.75]))
        builder = Zassenhaus(order=4, num_divisions=1, time=0.2)
        container = builder.run(hamiltonian).get_container()

        assert isinstance(container, PauliProductFormulaContainer)
        assert len(container.step_terms) == 2
        assert np.linalg.norm(_container_to_matrix(container) - _exact_matrix(hamiltonian, 0.2), ord=2) < 1e-12

    def test_non_hermitian_rejected(self):
        hamiltonian = QubitHamiltonian(pauli_strings=["X"], coefficients=np.array([1.0 + 0.25j]))
        with pytest.raises(ValueError, match="Non-Hermitian"):
            Zassenhaus(order=2, time=0.1).run(hamiltonian)

    def test_order_five_not_implemented(self):
        hamiltonian = QubitHamiltonian(pauli_strings=["X"], coefficients=np.array([1.0]))
        with pytest.raises(NotImplementedError, match="above 4 are not implemented"):
            Zassenhaus(order=5, time=0.1).run(hamiltonian)

    @pytest.mark.parametrize(
        ("hamiltonian", "expected"),
        [
            (
                QubitHamiltonian(pauli_strings=["X", "Z"], coefficients=np.array([0.7, -1.1])),
                2,
            ),
            (
                QubitHamiltonian(pauli_strings=["XI", "ZZ", "IX"], coefficients=np.array([0.8, -0.35, 0.6])),
                3,
            ),
            (
                _four_site_heisenberg(),
                9,
            ),
        ],
    )
    @pytest.mark.parametrize("order", [2, 3, 4])
    def test_slope_matches_order_plus_one(self, hamiltonian: QubitHamiltonian, expected: int, order: int):
        assert len(hamiltonian.pauli_strings) == expected
        slope = _fit_slope(hamiltonian, order=order)
        assert abs(slope - (order + 1)) < 0.1

    def test_partitioned_groups_smoke(self):
        hamiltonian = QubitHamiltonian(
            pauli_strings=["IIXX", "XXII", "IIZZ", "ZZII"],
            coefficients=np.array([1.0, 1.0, 0.5, 0.5]),
            term_partition=FlatPartition(strategy="commuting", groups=[[0, 1], [2, 3]]),
        )
        builder = Zassenhaus(order=3, num_divisions=2, time=0.2)
        container = builder.run(hamiltonian).get_container()
        assert isinstance(container, PauliProductFormulaContainer)
        assert container.step_reps == 2
        assert len(container.step_terms) >= 4

    def test_h2_sto3g_acceptance(self):
        structure = Structure(
            np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]),
            symbols=["H", "H"],
        )
        _, wfn_scf = create("scf_solver").run(
            structure,
            charge=0,
            spin_multiplicity=1,
            basis_or_guess="sto-3g",
        )
        hamiltonian = create("hamiltonian_constructor").run(wfn_scf.get_orbitals())
        n_spin_orbitals = 2 * hamiltonian.get_orbitals().get_num_molecular_orbitals()
        qubit_hamiltonian = create("qubit_mapper").run(
            hamiltonian,
            MajoranaMapping.jordan_wigner(n_spin_orbitals),
        )

        time = 0.1
        builder = Zassenhaus(order=4, num_divisions=32, time=time)
        approx = _builder_matrix(builder, qubit_hamiltonian)
        exact = _exact_matrix(qubit_hamiltonian, time)

        assert np.linalg.norm(approx - exact, ord=2) < 1e-6

    def test_heisenberg_acceptance(self):
        lattice = LatticeGraph.chain(4, periodic=False)
        grouped = create_heisenberg_hamiltonian(
            lattice,
            jx=1.0,
            jy=1.0,
            jz=1.0,
            include_term_groups=True,
        )
        ungrouped = create_heisenberg_hamiltonian(
            lattice,
            jx=1.0,
            jy=1.0,
            jz=1.0,
            include_term_groups=False,
        )

        time = 0.2
        grouped_builder = Zassenhaus(order=4, num_divisions=8, time=time)
        ungrouped_builder = Zassenhaus(order=4, num_divisions=8, time=time)

        grouped_container = grouped_builder.run(grouped).get_container()
        ungrouped_container = ungrouped_builder.run(ungrouped).get_container()

        assert isinstance(grouped_container, PauliProductFormulaContainer)
        assert isinstance(ungrouped_container, PauliProductFormulaContainer)
        assert len(grouped_container.step_terms) <= len(ungrouped_container.step_terms)
        assert np.linalg.norm(_container_to_matrix(grouped_container) - _exact_matrix(grouped, time), ord=2) < 5e-5
