"""Tests for Zassenhaus Hamiltonian unitary builder."""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from functools import lru_cache

import numpy as np
import pytest
import scipy.linalg

from qdk_chemistry.algorithms import create, registry
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution.zassenhaus import Zassenhaus
from qdk_chemistry.data import (
    AlgorithmRef,
    Circuit,
    FlatPartition,
    LatticeGraph,
    MajoranaMapping,
    QpeResult,
    QubitHamiltonian,
    Structure,
    UnitaryRepresentation,
)
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import PauliProductFormulaContainer
from qdk_chemistry.utils.model_hamiltonians import create_heisenberg_hamiltonian
from qdk_chemistry.utils.pauli_matrix import pauli_to_dense_matrix

from .reference_tolerances import float_comparison_absolute_tolerance, float_comparison_relative_tolerance


_SEED = 42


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


def _four_site_open_heisenberg(*, include_term_groups: bool = False) -> QubitHamiltonian:
    lattice = LatticeGraph.chain(4, periodic=False)
    return create_heisenberg_hamiltonian(
        lattice,
        jx=1.0,
        jy=1.0,
        jz=1.0,
        include_term_groups=include_term_groups,
    )


@lru_cache(maxsize=1)
def _h2_sto3g_qubit_hamiltonian() -> QubitHamiltonian:
    structure = Structure(
        np.array([[0.0, 0.0, -0.72], [0.0, 0.0, 0.72]], dtype=float),
        symbols=["H", "H"],
    )
    _, scf_wavefunction = create("scf_solver").run(
        structure,
        charge=0,
        spin_multiplicity=1,
        basis_or_guess="sto-3g",
    )
    active_orbitals = create(
        "active_space_selector",
        "qdk_valence",
        num_active_electrons=2,
        num_active_orbitals=2,
    ).run(scf_wavefunction).get_orbitals()
    active_hamiltonian = create("hamiltonian_constructor").run(active_orbitals)
    n_spin_orbitals = 2 * active_hamiltonian.get_orbitals().get_num_molecular_orbitals()
    return create("qubit_mapper").run(
        active_hamiltonian,
        MajoranaMapping.jordan_wigner(n_spin_orbitals),
    )


@lru_cache(maxsize=1)
def _h2_sto3g_iqpe_inputs() -> tuple[QubitHamiltonian, Circuit, float, float]:
    structure = Structure(
        np.array([[0.0, 0.0, -0.72], [0.0, 0.0, 0.72]], dtype=float),
        symbols=["H", "H"],
    )
    scf_energy, scf_wavefunction = create("scf_solver").run(
        structure,
        charge=0,
        spin_multiplicity=1,
        basis_or_guess="sto-3g",
    )
    assert np.isfinite(scf_energy)

    selector = create(
        "active_space_selector",
        "qdk_valence",
        num_active_electrons=2,
        num_active_orbitals=2,
    )
    active_orbitals = selector.run(scf_wavefunction).get_orbitals()

    constructor = create("hamiltonian_constructor")
    active_hamiltonian = constructor.run(active_orbitals)
    core_energy = float(active_hamiltonian.get_core_energy())

    mc_calculator = create("multi_configuration_calculator")
    casci_energy, casci_wavefunction = mc_calculator.run(active_hamiltonian, 1, 1)

    n_spin_orbitals = 2 * active_hamiltonian.get_orbitals().get_num_molecular_orbitals()
    qubit_hamiltonian = create("qubit_mapper").run(
        active_hamiltonian,
        MajoranaMapping.jordan_wigner(n_spin_orbitals),
    )

    top_configurations = casci_wavefunction.get_top_determinants(max_determinants=2)
    _, sparse_wavefunction = create("projected_multi_configuration_calculator").run(
        active_hamiltonian,
        list(top_configurations.keys()),
    )

    state_prep = create("state_prep", algorithm_name="sparse_isometry_gf2x").run(sparse_wavefunction)

    return (
        qubit_hamiltonian,
        state_prep,
        float(casci_energy),
        core_energy,
    )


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

    def test_matches_trotter_container_shape(self):
        hamiltonian = _four_site_open_heisenberg(include_term_groups=True)
        trotter = create("hamiltonian_unitary_builder", "trotter", order=2, time=0.1, num_divisions=3)
        zassenhaus = create("hamiltonian_unitary_builder", "zassenhaus", order=2, time=0.1, num_divisions=3)

        trotter_container = trotter.run(hamiltonian).get_container()
        zassenhaus_container = zassenhaus.run(hamiltonian).get_container()

        assert isinstance(trotter_container, PauliProductFormulaContainer)
        assert isinstance(zassenhaus_container, PauliProductFormulaContainer)
        assert trotter_container.step_reps == zassenhaus_container.step_reps == 3
        assert trotter_container.num_qubits == zassenhaus_container.num_qubits == hamiltonian.num_qubits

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

    def test_antihermitian_group_tolerates_small_real_noise_within_threshold(self):
        builder = Zassenhaus(order=4, time=0.1, weight_threshold=1e-12)
        antihermitian_group = QubitHamiltonian(pauli_strings=["X"], coefficients=np.array([5e-13 + 1j]))

        terms = builder._exponentiate_antihermitian_group([antihermitian_group], time_scale=1.0, atol=1e-12)

        assert len(terms) == 1
        assert terms[0].pauli_term == {0: "X"}
        assert np.isclose(terms[0].angle, -1.0, atol=1e-12)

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
                _four_site_open_heisenberg(),
                9,
            ),
        ],
    )
    @pytest.mark.parametrize("order", [2, 3, 4])
    def test_slope_matches_order_plus_one(self, hamiltonian: QubitHamiltonian, expected: int, order: int):
        assert len(hamiltonian.pauli_strings) == expected
        slope = _fit_slope(hamiltonian, order=order)
        assert abs(slope - (order + 1)) < 0.1

    @pytest.mark.parametrize("order", [2, 3, 4])
    def test_h2_sto3g_slope_matches_order_plus_one(self, order: int):
        slope = _fit_slope(_h2_sto3g_qubit_hamiltonian(), order=order)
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

    def test_h2_sto3g_single_step_accuracy(self):
        qubit_hamiltonian = _h2_sto3g_qubit_hamiltonian()
        time = 0.1
        builder = Zassenhaus(order=4, num_divisions=32, time=time)
        approx = _builder_matrix(builder, qubit_hamiltonian)
        exact = _exact_matrix(qubit_hamiltonian, time)

        assert np.linalg.norm(approx - exact, ord=2) < 1e-6

    def test_h2_iqpe_like_step_schedule_is_compacted(self):
        qubit_hamiltonian = _h2_sto3g_qubit_hamiltonian()
        builder = Zassenhaus(order=4, num_divisions=640, time=32.0, power=64, power_strategy="rescale")
        container = builder.run(qubit_hamiltonian).get_container()

        assert isinstance(container, PauliProductFormulaContainer)
        assert len(container.step_terms) <= 47

    def test_heisenberg_acceptance(self):
        grouped = _four_site_open_heisenberg(include_term_groups=True)
        ungrouped = _four_site_open_heisenberg(include_term_groups=False)

        time = 0.2
        grouped_builder = Zassenhaus(order=4, num_divisions=8, time=time)
        ungrouped_builder = Zassenhaus(order=4, num_divisions=8, time=time)

        grouped_container = grouped_builder.run(grouped).get_container()
        ungrouped_container = ungrouped_builder.run(ungrouped).get_container()

        assert isinstance(grouped_container, PauliProductFormulaContainer)
        assert isinstance(ungrouped_container, PauliProductFormulaContainer)
        assert np.linalg.norm(_container_to_matrix(grouped_container) - _exact_matrix(grouped, time), ord=2) < 5e-5

    @pytest.mark.slow
    def test_h2_sto3g_phase_estimation_reaches_chemical_accuracy(self):
        python_dir = Path(__file__).resolve().parents[1]
        child_env = dict(os.environ)
        child_env["OMP_NUM_THREADS"] = "1"
        child_env["OPENBLAS_NUM_THREADS"] = "1"
        child_env["MKL_NUM_THREADS"] = "1"
        child_env["NUMEXPR_NUM_THREADS"] = "1"
        src_dir = python_dir / "src"
        child_env["PYTHONPATH"] = (
            str(src_dir)
            if not child_env.get("PYTHONPATH")
            else str(src_dir) + os.pathsep + child_env["PYTHONPATH"]
        )

        helper = textwrap.dedent(
            f"""
            import json
            from qdk_chemistry.algorithms import create
            from qdk_chemistry.data import AlgorithmRef, QpeResult
            from tests.test_time_evolution_zassenhaus import _SEED, _h2_sto3g_iqpe_inputs

            qubit_hamiltonian, state_preparation, casci_energy, core_energy = _h2_sto3g_iqpe_inputs()
            evolution_time = 32.0
            iqpe = create("phase_estimation", "iterative", num_bits=7, shots_per_bit=3)
            iqpe.settings().set(
                "circuit_executor",
                AlgorithmRef("circuit_executor", "qdk_full_state_simulator", seed=_SEED),
            )
            iqpe.settings().set(
                "circuit_mapper",
                AlgorithmRef("controlled_circuit_mapper", "pauli_sequence"),
            )
            iqpe.settings().set(
                "unitary_builder",
                AlgorithmRef(
                    "hamiltonian_unitary_builder",
                    "zassenhaus",
                    time=evolution_time,
                    order=4,
                    num_divisions=640,
                    power_strategy="rescale",
                ),
            )

            result = iqpe.run(qubit_hamiltonian=qubit_hamiltonian, state_preparation=state_preparation)
            resolved = QpeResult.from_phase_fraction(
                method="iterative_zassenhaus_h2",
                phase_fraction=result.phase_fraction,
                evolution_time=evolution_time,
                branch_shifts=range(-20, 21),
                bits_msb_first=result.bits_msb_first,
                reference_energy=casci_energy - core_energy,
            )
            estimated_electronic_energy = (
                resolved.resolved_energy if resolved.resolved_energy is not None else resolved.raw_energy
            )
            estimated_total_energy = estimated_electronic_energy + core_energy
            print(
                "RESULT_JSON="
                + json.dumps(
                    {{
                        "phase_fraction": result.phase_fraction,
                        "bits": list(result.bits_msb_first),
                        "energy_error": abs(estimated_total_energy - casci_energy),
                    }}
                )
            )
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", helper],
            check=False,
            capture_output=True,
            text=True,
            timeout=900,
            cwd=python_dir,
            env=child_env,
        )
        assert result.returncode == 0, f"IQPE helper failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

        payload_line = next(
            (line for line in reversed(result.stdout.splitlines()) if line.startswith("RESULT_JSON=")),
            None,
        )
        assert payload_line is not None, f"Missing RESULT_JSON marker in helper output:\n{result.stdout}"
        payload = json.loads(payload_line.removeprefix("RESULT_JSON="))
        assert payload["energy_error"] < 1.6e-3, payload
