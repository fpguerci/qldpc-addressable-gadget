"""Layer 2 - the measurement record: where each measurement is, per code, so that detectors are written by name.

stim refers to a measurement only by counting backwards from the end of the record: stim.target_rec(-m) is the m-th
measurement from the end. That number depends on everything that was measured afterwards (rounds of the other code,
measurements of the data, ...), so writing it by hand in the mains ties every detector to the history of the circuit.

The MeasurementRecord instead stores the absolute position (0, 1, 2, ... in the order of the measurements) of the
last block of measurements of each code: X ancillas, Z ancillas, data. When a detector is written it converts it
into rec(-m):
    -m = absolute position - measurements made so far (circuit.num_measurements).

Gate correlations. After a gate between two codes (or a fold inside a code) a stabilizer A becomes
A * (product of stabilizers B): its next detector must also contain the measurements of those B made
BEFORE the gate, i.e. the last measurements of B at the time of the gate. The function that applies the gate
stores them with correlate(); the next round (or the final measurement) of the code of A puts them into its
detectors and removes them.
Two gates on the same kind of stabilizers of the same code without a round in between are not supported
(the second correlation would have to be propagated through the first one): correlate() stops with an error.
"""
from typing import Dict, List, Optional

import stim

from .geometry import Geometry

BLOCKS = ("X", "Z", "data")       # blocks of measurements of a code: X ancillas, Z ancillas, data qubits


def _block_size(geometry: Geometry, block: str) -> int:
    """Return the number of measurements of a block ("X" ancillas, "Z" ancillas or "data") of the code."""
    return len({"X": geometry.measure_x_positions, "Z": geometry.measure_z_positions,
                "data": geometry.data_positions}[block])


class MeasurementRecord:
    """Positions of the measurements of the codes of a circuit and pending gate correlations.

    One record is shared by all the codes of a circuit; a code is identified by its Geometry object (by id).
    The functions that build the circuit annotate it (prepared, measured, correlate) right after appending the
    corresponding operations; the functions that write detectors and observables read it (block, targets,
    take_correlations). Blocks are "X" (X ancillas), "Z" (Z ancillas) and "data" (data qubits).
    """

    def __init__(self):
        """Create an empty record: no code prepared, no block measured, no pending correlation."""
        self._basis: Dict[int, str] = {}                             # code -> preparation basis of the data
        self._block: Dict[tuple, int] = {}                           # (code, block) -> position of the last block
        self._pending: Dict[tuple, Dict[int, List[int]]] = {}        # (code, "X"/"Z") -> ancilla -> [positions]

    # ---- annotations (made by the functions that prepare, measure or apply gates) -----------------------------

    def prepared(self, geometry: Geometry, basis: str) -> None:
        """Record that the data of the code have been prepared in |0> (basis "Z") or |+> (basis "X")."""
        self._basis[id(geometry)] = basis

    def measured(self, geometry: Geometry, block: str, circuit: stim.Circuit) -> None:
        """Record that block `block` of the code has just been measured.

        Must be called right after the measurement, while those are the last measurements of the circuit:
        the position of the block is computed from circuit.num_measurements.

        Args:
            geometry: the code.
            block: "X", "Z" or "data".
            circuit: the circuit that has just received the measurements.
        """
        self._block[(id(geometry), block)] = circuit.num_measurements - _block_size(geometry, block)

    def correlate(self, geometry: Geometry, block: str, correlations: Dict[int, List[int]],
                  other: Geometry, other_block: str) -> None:
        """Store the correlations created by a gate, to be added to the next detectors of `block`.

        After the gate, the next detector of each `block` ancilla q of `geometry` must also contain the last
        measurement (made before the gate) of the `other_block` ancillas of `other` listed in correlations[q].
        Their absolute positions are fixed now, so later rounds of `other` do not change them.

        Args:
            geometry: code whose stabilizers were changed by the gate.
            block: "X" or "Z", the kind of stabilizers of `geometry` affected.
            correlations: local ancilla q of `geometry` -> local ancillas of `other` whose product it acquired.
            other: code providing the extra stabilizers (can be `geometry` itself, e.g. for a fold).
            other_block: "X" or "Z", the kind of the extra stabilizers.

        Raises:
            RuntimeError: if the `other_block` ancillas of `other` were never measured, or if correlations for
                the same (code, block) are still pending (two gates without a round in between).
        """
        start = self.block(other, other_block)
        if start is None:
            raise RuntimeError(f"correlation with {other_block} ancillas never measured")
        key = (id(geometry), block)
        if key in self._pending:
            raise RuntimeError(f"two gates on the {block} stabilizers of the same code without a round in between "
                               "(unsupported case)")
        self._pending[key] = {q: [start + s for s in others] for q, others in correlations.items()}

    # ---- reads (made by rounds, final measurement and mains) ---------------------------------------------------

    def basis(self, geometry: Geometry) -> str:
        """Return the preparation basis ("Z" or "X") of the data of the code."""
        return self._basis[id(geometry)]

    def block(self, geometry: Geometry, block: str) -> Optional[int]:
        """Return the absolute position of the first measurement of the last `block` of the code (None: never)."""
        return self._block.get((id(geometry), block))

    def pending(self, geometry: Geometry, block: str) -> bool:
        """Tell whether correlations of a gate are still to be put into the `block` detectors of the code."""
        return (id(geometry), block) in self._pending

    def take_correlations(self, geometry: Geometry, block: str) -> Dict[int, List[int]]:
        """Remove and return the pending correlations for the `block` detectors of the code ({} if none).

        Returns:
            Local ancilla q -> absolute positions of the extra measurements for its next detector.
        """
        return self._pending.pop((id(geometry), block), {})

    @staticmethod
    def rec(circuit: stim.Circuit, positions: List[int]) -> List[stim.GateTarget]:
        """Convert absolute positions into stim.target_rec(position - measurements made so far).

        Valid only for instructions appended to `circuit` right now (before any further measurement).
        """
        total = circuit.num_measurements
        return [stim.target_rec(p - total) for p in positions]

    def targets(self, circuit: stim.Circuit, geometry: Geometry, block: str,
                indices: List[int]) -> List[stim.GateTarget]:
        """Return the last measurements of the qubits `indices` of block `block` of the code, as stim rec targets.

        Example (an observable on the final data measurement): record.targets(circuit, ldpc, "data", x_copy).

        Args:
            circuit: circuit the targets will be appended to (fixes the current end of the record).
            geometry: the code.
            block: "X", "Z" or "data".
            indices: local indices of the qubits inside the block.

        Raises:
            RuntimeError: if the block was never measured.
        """
        start = self.block(geometry, block)
        if start is None:
            raise RuntimeError(f"block {block} never measured")
        return self.rec(circuit, [start + q for q in indices])
