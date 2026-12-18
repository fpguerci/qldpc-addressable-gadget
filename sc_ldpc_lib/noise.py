"""Layer 2 - noise model: every noisy operation of the circuit goes through here.

    2-qubit gate (CNOT, CZ)     -> right after, DEPOLARIZE2(after_gate_depolarization)
    reset in basis B            -> right after, an "anti-basis" error (X_ERROR if B = Z, Z_ERROR if B = X)
    measurement in basis B      -> right before, an anti-basis error
    measurement + reset (MR)    -> anti-basis error before and after
1-qubit gates (H, S) are added directly to the circuit, without noise.

The three probabilities default to 0 (noiseless circuit); for the one-parameter circuit-level noise of the
paper use CircuitParameters.uniform(p).

All the append_* functions modify the circuit passed in (they extend it) and return nothing.
"""
from dataclasses import dataclass
from typing import List

import stim


def append_anti_basis_error(circuit: stim.Circuit, targets: List[int], p: float, basis: str) -> None:
    """Add an error that flips the state in the given basis.

    An X_ERROR does not change |+>, a Z_ERROR does not change |0>: to corrupt a reset or a measurement in
    basis B the error of the other basis is needed. With p = 0 it writes nothing (the circuit stays clean).

    Args:
        circuit: circuit to add the error to.
        targets: stim indices of the qubits.
        p: probability of the error.
        basis: "Z" -> X_ERROR, "X" -> Z_ERROR.
    """
    if p > 0:
        circuit.append_operation("Z_ERROR" if basis == "X" else "X_ERROR", targets, p)


@dataclass
class CircuitParameters:
    """The three error probabilities of the circuit-level noise model, and the noisy operations.

    Fields:
        after_gate_depolarization: after every 2-qubit gate, DEPOLARIZE2 with this probability.
        before_measure_flip_probability: before every measurement, a flip with this probability.
        after_reset_flip_probability: after every reset, a flip with this probability.
    """
    after_gate_depolarization: float = 0
    before_measure_flip_probability: float = 0
    after_reset_flip_probability: float = 0

    @classmethod
    def uniform(cls, p: float) -> "CircuitParameters":
        """One-parameter circuit-level noise, as in the paper.

        Args:
            p: physical error probability.

        Returns:
            CircuitParameters with the same p for gates, measurements and resets.
        """
        return cls(p, p, p)

    def append_CZ_depolarization(self, circuit: stim.Circuit, targets: List[int]) -> None:
        """Add CZ and then the 2-qubit depolarization on the same pairs.

        Args:
            circuit: circuit to extend.
            targets: pairs of qubits one after the other, [a1, b1, a2, b2, ...].
        """
        circuit.append_operation("CZ", targets)
        if self.after_gate_depolarization > 0:
            circuit.append_operation("DEPOLARIZE2", targets, self.after_gate_depolarization)

    def append_CNOT_depolarization(self, circuit: stim.Circuit, targets: List[int]) -> None:
        """Add CNOT and then the 2-qubit depolarization on the same pairs.

        Args:
            circuit: circuit to extend.
            targets: (control, target) pairs one after the other, [c1, t1, c2, t2, ...].
        """
        circuit.append_operation("CNOT", targets)
        if self.after_gate_depolarization > 0:
            circuit.append_operation("DEPOLARIZE2", targets, self.after_gate_depolarization)

    def append_measure_reset(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        """Add measurement and reset (MRZ / MRX), with an error before the measurement and one after the reset.

        Each measured qubit adds a result at the end of the measurement record, in the order of `targets`.

        Args:
            circuit: circuit to extend.
            targets: stim indices of the qubits.
            basis: basis of the measurement and of the reset ("Z" or "X").
        """
        append_anti_basis_error(circuit, targets, self.before_measure_flip_probability, basis)
        circuit.append_operation("MR" + basis, targets)
        append_anti_basis_error(circuit, targets, self.after_reset_flip_probability, basis)

    def append_measure(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        """Add a measurement (MZ / MX) with the error right before it.

        Args:
            circuit: circuit to extend.
            targets: stim indices of the qubits (the results enter the record in this order).
            basis: basis of the measurement ("Z" or "X").
        """
        append_anti_basis_error(circuit, targets, self.before_measure_flip_probability, basis)
        circuit.append_operation("M" + basis, targets)

    def append_reset(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        """Add a reset (RZ -> |0>, RX -> |+>) with the error right after it.

        Args:
            circuit: circuit to extend.
            targets: stim indices of the qubits.
            basis: basis of the reset ("Z" or "X").
        """
        circuit.append_operation("R" + basis, targets)
        append_anti_basis_error(circuit, targets, self.after_reset_flip_probability, basis)
