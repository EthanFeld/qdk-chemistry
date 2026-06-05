r"""QDK/Chemistry implementation of Zassenhaus product formulas.

References:
    Wilcox, R. M. "Exponential Operators and Parameter Differentiation in Quantum Physics."
    *Journal of Mathematical Physics* 8.4 (1967): 962-982.

    Casas, Fernando, Ander Murua, and Mladen Nadinic. "Efficient computation of the Zassenhaus formula."
    *Computer Physics Communications* 183.11 (2012): 2386-2391.

"""

# --------------------------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
# --------------------------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import scipy.linalg
import scipy.optimize

from qdk_chemistry.algorithms.hamiltonian_unitary_builder.base import TimeEvolutionBuilder, TimeEvolutionSettings
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution._grouping import GroupedPauliEvolutionMixin
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution.qdrift import QDrift
from qdk_chemistry.data import QubitHamiltonian, UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)
from qdk_chemistry.utils import Logger
from qdk_chemistry.utils.pauli_commutation import commutator, do_pauli_labels_commute, get_commutation_checker
from qdk_chemistry.utils.pauli_matrix import pauli_to_dense_matrix

__all__: list[str] = ["Zassenhaus", "ZassenhausSettings"]


class ZassenhausSettings(TimeEvolutionSettings):
    """Settings for Zassenhaus product-formula builder."""

    def __init__(self):
        """Initialize Zassenhaus settings."""
        super().__init__()
        self._set_default(
            "order",
            "int",
            2,
            "Zassenhaus truncation order. Supported orders are 1, 2, 3, and 4.",
        )
        self._set_default(
            "num_divisions",
            "int",
            0,
            "Explicit number of Zassenhaus divisions (0 means one division).",
        )
        self._set_default(
            "weight_threshold",
            "float",
            1e-12,
            "Absolute threshold for pruning small Pauli coefficients in nested commutators.",
        )
        self._set_default(
            "merge_duplicate_terms",
            "bool",
            True,
            "Fuse identical Pauli terms within consecutive commuting runs to reduce circuit depth.",
        )
        self._set_default(
            "commutation_type",
            "string",
            "general",
            "Commutation check for duplicate fusion: 'qubit_wise' or 'general'.",
            ["qubit_wise", "general"],
        )


class Zassenhaus(GroupedPauliEvolutionMixin, TimeEvolutionBuilder):
    """Zassenhaus product-formula builder."""

    def __init__(
        self,
        order: int = 2,
        *,
        time: float = 0.0,
        num_divisions: int = 0,
        weight_threshold: float = 1e-12,
        merge_duplicate_terms: bool = True,
        commutation_type: str = "general",
        power: int = 1,
        power_strategy: str = "repeat",
    ):
        """Initialize Zassenhaus builder."""
        super().__init__()
        self._settings = ZassenhausSettings()
        self._settings.set("time", time)
        self._settings.set("power", power)
        self._settings.set("power_strategy", power_strategy)
        self._settings.set("order", order)
        self._settings.set("num_divisions", num_divisions)
        self._settings.set("weight_threshold", weight_threshold)
        self._settings.set("merge_duplicate_terms", merge_duplicate_terms)
        self._settings.set("commutation_type", commutation_type)

    def _run_impl(self, qubit_hamiltonian: QubitHamiltonian) -> UnitaryRepresentation:
        """Construct the unitary representation using Zassenhaus recursion."""
        effective_time, power_repetitions = self._resolve_power()
        order = self._settings.get("order")
        weight_threshold = self._settings.get("weight_threshold")

        if order < 1:
            raise NotImplementedError("Zassenhaus orders must be positive integers.")
        if order > 4:
            raise NotImplementedError("Zassenhaus orders above 4 are not implemented.")
        if not qubit_hamiltonian.is_hermitian(tolerance=weight_threshold):
            raise ValueError("Non-Hermitian Hamiltonian: coefficients have nonzero imaginary parts.")

        num_divisions = max(self._settings.get("num_divisions"), 1)
        delta = effective_time / num_divisions
        step_terms = self._zassenhaus_step(qubit_hamiltonian, time=delta, order=order)

        container = PauliProductFormulaContainer(
            step_terms=step_terms,
            step_reps=num_divisions * power_repetitions,
            num_qubits=qubit_hamiltonian.num_qubits,
        )
        return UnitaryRepresentation(container=container)

    def _zassenhaus_step(
        self,
        qubit_hamiltonian: QubitHamiltonian,
        *,
        time: float,
        order: int,
    ) -> list[ExponentiatedPauliTerm]:
        """Build a single Zassenhaus step."""
        atol = self._settings.get("weight_threshold")
        if not any(abs(complex(coeff).real) > atol for coeff in qubit_hamiltonian.coefficients):
            Logger.warn("No coefficients above the tolerance; returning empty term list.")
            return []

        grouped_hamiltonians = self._group_terms(qubit_hamiltonian)
        active_groups: list[tuple[list[QubitHamiltonian], QubitHamiltonian]] = []
        for group in grouped_hamiltonians:
            group_sum = self._sum_hamiltonians(group, template=qubit_hamiltonian, atol=atol)
            if not self._is_zero_hamiltonian(group_sum, atol=atol):
                active_groups.append((group, group_sum))

        if not active_groups:
            Logger.warn("Term partition produced no groups; returning empty term list.")
            return []

        matrix_order_terms = self._zassenhaus_groups_matrix_order(active_groups, time=time, order=order, atol=atol)
        step_terms = list(reversed(matrix_order_terms))
        if self._settings.get("merge_duplicate_terms"):
            commute_fn = get_commutation_checker(self._settings.get("commutation_type"))
            step_terms = QDrift._merge_duplicate_terms(step_terms, commute_fn=commute_fn)
        return step_terms

    def _group_terms(
        self,
        qubit_hamiltonian: QubitHamiltonian,
    ) -> list[list[QubitHamiltonian]]:
        """Group Hamiltonian terms, defaulting to commuting blocks when unpartitioned."""
        if qubit_hamiltonian.term_partition is not None:
            return super()._group_terms(qubit_hamiltonian)

        labels = qubit_hamiltonian.pauli_strings
        coeffs = qubit_hamiltonian.coefficients
        groups: list[list[int]] = []

        for i, label in enumerate(labels):
            placed = False
            for group in groups:
                if all(do_pauli_labels_commute(label, labels[j]) for j in group):
                    group.append(i)
                    placed = True
                    break
            if not placed:
                groups.append([i])

        return [
            [
                QubitHamiltonian(
                    pauli_strings=[labels[i] for i in group],
                    coefficients=np.asarray([coeffs[i] for i in group]),
                    encoding=qubit_hamiltonian.encoding,
                    fermion_mode_order=qubit_hamiltonian.fermion_mode_order,
                    tapering=qubit_hamiltonian.tapering,
                )
            ]
            for group in groups
        ]

    def _zassenhaus_groups_matrix_order(
        self,
        grouped_hamiltonians: list[tuple[list[QubitHamiltonian], QubitHamiltonian]],
        *,
        time: float,
        order: int,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Recursively assemble factors in matrix order."""
        head_layers, head_hamiltonian = grouped_hamiltonians[0]
        factors = self._exponentiate_group(head_layers, time=time, atol=atol)
        if len(grouped_hamiltonians) == 1:
            return factors

        tail_factors = self._zassenhaus_groups_matrix_order(grouped_hamiltonians[1:], time=time, order=order, atol=atol)
        rest_hamiltonian = self._sum_hamiltonians(
            [group_sum for _, group_sum in grouped_hamiltonians[1:]],
            template=head_hamiltonian,
            atol=atol,
        )
        correction_factors = self._correction_terms(
            h_head=head_hamiltonian,
            h_rest=rest_hamiltonian,
            time=time,
            order=order,
            atol=atol,
        )
        return factors + tail_factors + correction_factors

    def _exponentiate_group(
        self,
        group: list[QubitHamiltonian],
        *,
        time: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Exponentiate one grouped Hamiltonian in matrix order."""
        factors: list[ExponentiatedPauliTerm] = []
        for subgroup in group:
            factors.extend(self._exponentiate_commuting(subgroup, time=time, atol=atol))
        return factors

    def _correction_terms(
        self,
        *,
        h_head: QubitHamiltonian,
        h_rest: QubitHamiltonian,
        time: float,
        order: int,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Build explicit Zassenhaus correction factors in matrix order."""
        if order < 2:
            return []

        if self._is_zero_hamiltonian(self._pruned_commutator(h_head, h_rest, atol=atol), atol=atol):
            return []

        x_gen = (-1j) * h_head
        y_gen = (-1j) * h_rest

        xy = self._pruned_commutator(x_gen, y_gen, atol=atol)
        if self._is_zero_hamiltonian(xy, atol=atol):
            return []

        corrections: list[tuple[int, QubitHamiltonian, str]] = [
            (2, self._prune_hamiltonian((-0.5) * xy, template=x_gen, atol=atol), "symmetric" if order == 4 else "first")
        ]

        x_xy = self._pruned_commutator(x_gen, xy, atol=atol)
        y_xy = self._pruned_commutator(y_gen, xy, atol=atol)
        if order >= 3:
            c3 = self._prune_hamiltonian((1 / 3) * y_xy + (1 / 6) * x_xy, template=x_gen, atol=atol)
            corrections.append((3, c3, "first"))

        if order >= 4:
            x_x_xy = self._pruned_commutator(x_gen, x_xy, atol=atol)
            y_x_xy = self._pruned_commutator(y_gen, x_xy, atol=atol)
            y_y_xy = self._pruned_commutator(y_gen, y_xy, atol=atol)
            c4 = self._prune_hamiltonian(
                (-1 / 24) * x_x_xy + (-1 / 8) * y_x_xy + (-1 / 8) * y_y_xy,
                template=x_gen,
                atol=atol,
            )
            corrections.append((4, c4, "first"))

        factors: list[ExponentiatedPauliTerm] = []
        for degree, exponent, split_kind in corrections:
            if self._is_zero_hamiltonian(exponent, atol=atol):
                continue
            factors.extend(
                self._split_exponential(exponent, time_scale=time**degree, split_kind=split_kind, atol=atol)
            )
        return factors

    def _split_exponential(
        self,
        exponent: QubitHamiltonian,
        *,
        time_scale: float,
        split_kind: str,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        r"""Realize ``exp(time_scale * exponent)`` as Pauli rotations.

        Naively flattening a multi-term correction exponential into a first-order
        Pauli sequence destroys the cancellation pattern that gives the
        Zassenhaus recursion its target order. For correction Hamiltonians with
        multiple noncommuting groups, use a local second-order symmetric
        realization instead; since the correction scales as ``time_scale = t^d``
        with ``d >= 2``, the induced error is ``O(time_scale^3)`` and therefore
        does not change the outer product formula order through fourth order.
        """
        if split_kind not in {"first", "symmetric"}:
            raise ValueError(f"Unsupported split kind {split_kind!r}.")

        grouped_hamiltonians = self._group_terms(exponent)
        active_groups: list[list[QubitHamiltonian]] = []
        for group in grouped_hamiltonians:
            group_sum = self._sum_hamiltonians(group, template=exponent, atol=atol)
            if not self._is_zero_hamiltonian(group_sum, atol=atol):
                active_groups.append(group)

        if not active_groups:
            return []

        if len(active_groups) == 1:
            return self._exponentiate_antihermitian_group(active_groups[0], time_scale=time_scale, atol=atol)

        provisional = self._second_order_split(active_groups, time_scale=time_scale, atol=atol)
        return self._refine_exponential_terms(exponent, terms=provisional, time_scale=time_scale, atol=atol)

    def _second_order_split(
        self,
        grouped_hamiltonians: list[list[QubitHamiltonian]],
        *,
        time_scale: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Realize an anti-Hermitian Hamiltonian with a symmetric second-order split."""
        if len(grouped_hamiltonians) == 1:
            return self._exponentiate_antihermitian_group(grouped_hamiltonians[0], time_scale=time_scale, atol=atol)

        factors: list[ExponentiatedPauliTerm] = []
        for group in grouped_hamiltonians[:-1]:
            factors.extend(self._exponentiate_antihermitian_group(group, time_scale=0.5 * time_scale, atol=atol))

        factors.extend(self._exponentiate_antihermitian_group(grouped_hamiltonians[-1], time_scale=time_scale, atol=atol))

        for group in reversed(grouped_hamiltonians[:-1]):
            factors.extend(self._exponentiate_antihermitian_group(group, time_scale=0.5 * time_scale, atol=atol))

        return factors

    def _exponentiate_antihermitian_group(
        self,
        group: list[QubitHamiltonian],
        *,
        time_scale: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Exponentiate one commuting anti-Hermitian group into Pauli rotations."""
        angle_tol = max(atol, 100 * np.finfo(float).eps)
        factors: list[ExponentiatedPauliTerm] = []
        for subgroup in group:
            for label, coeff in zip(subgroup.pauli_strings, subgroup.coefficients, strict=True):
                theta = 1j * time_scale * complex(coeff)
                if abs(theta) <= angle_tol:
                    continue
                if abs(theta.imag) > angle_tol:
                    raise ValueError("Zassenhaus correction generated a non-real Pauli rotation angle.")
                angle = float(theta.real)
                if abs(angle) <= angle_tol:
                    continue
                factors.append(ExponentiatedPauliTerm(pauli_term=self._pauli_label_to_map(label), angle=angle))
        return factors

    def _refine_exponential_terms(
        self,
        exponent: QubitHamiltonian,
        *,
        terms: list[ExponentiatedPauliTerm],
        time_scale: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Refine a Pauli-rotation sequence against the exact correction unitary.

        The sequence returned by `_second_order_split` is already close to the
        exact correction unitary for the small correction scales encountered
        here. A local least-squares refinement recovers the exact matrix much
        more accurately without changing the exposed container type.
        """
        if not terms:
            return []
        if exponent.num_qubits > 4 or len(terms) > 64:
            return terms

        angle_tol = max(atol, 100 * np.finfo(float).eps)
        target = scipy.linalg.expm(time_scale * exponent.to_matrix())
        # Re-optimize the existing symmetric split instead of expanding the basis.
        # This mirrors the repo's general preference for exact schedule compaction:
        # improve angles first, then fuse duplicates only when algebraically safe.
        candidate_terms = [ExponentiatedPauliTerm(pauli_term=dict(term.pauli_term), angle=0.0) for term in terms]
        initial = np.asarray([term.angle for term in terms], dtype=float)

        try:
            result, residual_norm = self._solve_refined_angles(
                exponent=exponent,
                target=target,
                terms=candidate_terms,
                initial=initial,
                angle_tol=angle_tol,
                max_nfev=200,
            )
        except Exception as exc:
            Logger.warn(
                "Zassenhaus correction refinement failed; using provisional symmetric split instead. "
                f"Reason: {type(exc).__name__}: {exc}"
            )
            return terms

        if not result.success:
            Logger.warn(
                "Zassenhaus correction refinement did not converge; using provisional symmetric split instead. "
                f"Status={result.status}, message={result.message!r}."
            )
            return terms
        if residual_norm > 1e-7:
            Logger.warn(
                "Zassenhaus correction refinement residual too large; using provisional symmetric split instead. "
                f"Residual={residual_norm:.3e}."
            )
            return terms

        refined: list[ExponentiatedPauliTerm] = []
        for term, angle in zip(candidate_terms, result.x, strict=True):
            if abs(angle) <= angle_tol:
                continue
            refined.append(ExponentiatedPauliTerm(pauli_term=dict(term.pauli_term), angle=float(angle)))
        return self._prune_refined_terms(
            exponent=exponent,
            target=target,
            refined=refined,
            angle_tol=angle_tol,
            atol=atol,
        )

    def _solve_refined_angles(
        self,
        *,
        exponent: QubitHamiltonian,
        target: np.ndarray,
        terms: list[ExponentiatedPauliTerm],
        initial: np.ndarray,
        angle_tol: float,
        max_nfev: int,
    ) -> tuple[scipy.optimize.OptimizeResult, float]:
        """Solve for Pauli rotation angles reproducing a target unitary."""
        candidate_labels = [self._pauli_map_to_label(term.pauli_term, exponent.num_qubits) for term in terms]
        paulis = [pauli_to_dense_matrix([label], np.array([1.0], dtype=complex)) for label in candidate_labels]

        def _build(angles: np.ndarray) -> np.ndarray:
            unitary = np.eye(target.shape[0], dtype=complex)
            for pauli, angle in zip(paulis, angles, strict=True):
                if abs(angle) <= angle_tol:
                    continue
                unitary = unitary @ scipy.linalg.expm(-1j * angle * pauli)
            return unitary

        def _residual(angles: np.ndarray) -> np.ndarray:
            delta = _build(angles) - target
            return np.concatenate([delta.real.ravel(), delta.imag.ravel()])

        result = scipy.optimize.least_squares(
            _residual,
            initial,
            xtol=1e-12,
            ftol=1e-12,
            gtol=1e-12,
            max_nfev=max_nfev,
        )
        residual_norm = np.linalg.norm(_residual(result.x))
        return result, residual_norm

    def _prune_refined_terms(
        self,
        *,
        exponent: QubitHamiltonian,
        target: np.ndarray,
        refined: list[ExponentiatedPauliTerm],
        angle_tol: float,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Greedily remove redundant refined terms while preserving the target matrix."""
        if len(refined) <= 1:
            return refined

        prune_tol = max(1e-9, 1e3 * atol)
        current = [ExponentiatedPauliTerm(pauli_term=dict(term.pauli_term), angle=term.angle) for term in refined]

        while True:
            label_counts: dict[str, int] = {}
            candidate_labels = [self._pauli_map_to_label(term.pauli_term, exponent.num_qubits) for term in current]
            for label in candidate_labels:
                label_counts[label] = label_counts.get(label, 0) + 1

            duplicate_indices = [i for i, label in enumerate(candidate_labels) if label_counts[label] > 1]
            if not duplicate_indices:
                return current

            best_terms: list[ExponentiatedPauliTerm] | None = None
            best_norm: float | None = None
            current_angles = np.asarray([term.angle for term in current], dtype=float)

            for remove_idx in duplicate_indices:
                trial_terms = current[:remove_idx] + current[remove_idx + 1 :]
                trial_initial = np.delete(current_angles, remove_idx)
                try:
                    result, residual_norm = self._solve_refined_angles(
                        exponent=exponent,
                        target=target,
                        terms=trial_terms,
                        initial=trial_initial,
                        angle_tol=angle_tol,
                        max_nfev=100,
                    )
                except Exception:
                    continue

                if not result.success or residual_norm > prune_tol:
                    continue

                pruned_terms = []
                for term, angle in zip(trial_terms, result.x, strict=True):
                    if abs(angle) <= angle_tol:
                        continue
                    pruned_terms.append(ExponentiatedPauliTerm(pauli_term=dict(term.pauli_term), angle=float(angle)))

                if best_terms is None or residual_norm < best_norm:
                    best_terms = pruned_terms
                    best_norm = residual_norm

            if best_terms is None:
                return current
            current = best_terms

    @staticmethod
    def _pauli_map_to_label(pauli_term: dict[int, str], num_qubits: int) -> str:
        """Convert sparse Pauli-term maps back into dense labels."""
        chars = ["I"] * num_qubits
        for qubit_index, pauli_op in pauli_term.items():
            chars[num_qubits - 1 - qubit_index] = pauli_op
        return "".join(chars)

    def _sum_hamiltonians(
        self,
        hamiltonians: list[QubitHamiltonian],
        *,
        template: QubitHamiltonian,
        atol: float,
    ) -> QubitHamiltonian:
        """Sum Hamiltonians and prune small coefficients."""
        if not hamiltonians:
            return self._zero_hamiltonian(num_qubits=template.num_qubits, template=template)

        total = hamiltonians[0]
        for hamiltonian in hamiltonians[1:]:
            total = total + hamiltonian
        return self._prune_hamiltonian(total, template=template, atol=atol)

    def _pruned_commutator(
        self,
        h_a: QubitHamiltonian,
        h_b: QubitHamiltonian,
        *,
        atol: float,
    ) -> QubitHamiltonian:
        """Compute and prune a commutator."""
        return self._prune_hamiltonian(commutator(h_a, h_b), template=h_a, atol=atol)

    def _prune_hamiltonian(
        self,
        hamiltonian: QubitHamiltonian,
        *,
        template: QubitHamiltonian,
        atol: float,
    ) -> QubitHamiltonian:
        """Drop tiny terms and merge duplicate labels."""
        merged: dict[str, complex] = {}
        for label, coeff in zip(hamiltonian.pauli_strings, hamiltonian.coefficients, strict=True):
            merged[label] = merged.get(label, 0.0j) + complex(coeff)

        filtered = [(label, coeff) for label, coeff in merged.items() if abs(coeff) > atol]
        if not filtered:
            return self._zero_hamiltonian(num_qubits=template.num_qubits, template=template)

        return QubitHamiltonian(
            pauli_strings=[label for label, _ in filtered],
            coefficients=np.asarray([coeff for _, coeff in filtered], dtype=complex),
            encoding=template.encoding,
            fermion_mode_order=template.fermion_mode_order,
            tapering=template.tapering,
        )

    @staticmethod
    def _is_zero_hamiltonian(hamiltonian: QubitHamiltonian, *, atol: float) -> bool:
        """Return ``True`` when every coefficient is numerically zero."""
        return not any(abs(complex(coeff)) > atol for coeff in hamiltonian.coefficients)

    @staticmethod
    def _zero_hamiltonian(num_qubits: int, *, template: QubitHamiltonian) -> QubitHamiltonian:
        """Build a zero Hamiltonian that preserves metadata."""
        return QubitHamiltonian(
            pauli_strings=["I" * num_qubits],
            coefficients=np.asarray([0.0], dtype=complex),
            encoding=template.encoding,
            fermion_mode_order=template.fermion_mode_order,
            tapering=template.tapering,
        )

    def name(self) -> str:
        """Return builder name."""
        return "zassenhaus"

    def type_name(self) -> str:
        """Return builder type."""
        return "hamiltonian_unitary_builder"
