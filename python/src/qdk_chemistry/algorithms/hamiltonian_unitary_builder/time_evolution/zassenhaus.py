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

from qdk_chemistry.algorithms.hamiltonian_unitary_builder.base import TimeEvolutionBuilder, TimeEvolutionSettings
from qdk_chemistry.algorithms.hamiltonian_unitary_builder.time_evolution._grouping import GroupedPauliEvolutionMixin
from qdk_chemistry.data import QubitHamiltonian, UnitaryRepresentation
from qdk_chemistry.data.unitary_representation.containers.pauli_product_formula import (
    ExponentiatedPauliTerm,
    PauliProductFormulaContainer,
)
from qdk_chemistry.utils import Logger
from qdk_chemistry.utils.pauli_commutation import commutator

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


class Zassenhaus(GroupedPauliEvolutionMixin, TimeEvolutionBuilder):
    """Zassenhaus product-formula builder."""

    def __init__(
        self,
        order: int = 2,
        *,
        time: float = 0.0,
        num_divisions: int = 0,
        weight_threshold: float = 1e-12,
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
        return list(reversed(matrix_order_terms))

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
            factors.extend(self._split_exponential(exponent, time_scale=time**degree, split_kind=split_kind, atol=atol))
        return factors

    def _split_exponential(
        self,
        exponent: QubitHamiltonian,
        *,
        time_scale: float,
        split_kind: str,
        atol: float,
    ) -> list[ExponentiatedPauliTerm]:
        """Split ``exp(time_scale * exponent)`` into single-Pauli rotations."""
        forward: list[ExponentiatedPauliTerm] = []
        for label, coeff in zip(exponent.pauli_strings, exponent.coefficients, strict=True):
            theta = 1j * time_scale * complex(coeff)
            if abs(theta) <= atol:
                continue
            if abs(theta.imag) > atol:
                raise ValueError("Zassenhaus correction generated a non-real Pauli rotation angle.")
            angle = float(theta.real)
            if abs(angle) <= atol:
                continue
            forward.append(ExponentiatedPauliTerm(pauli_term=self._pauli_label_to_map(label), angle=angle))

        if split_kind == "first":
            return forward
        if split_kind != "symmetric":
            raise ValueError(f"Unsupported split kind {split_kind!r}.")

        half_steps = [
            ExponentiatedPauliTerm(pauli_term=dict(term.pauli_term), angle=0.5 * term.angle) for term in forward
        ]
        return half_steps + list(reversed(half_steps))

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
