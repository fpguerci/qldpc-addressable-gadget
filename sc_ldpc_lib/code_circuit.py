"""Layer 3 - circuit pieces of a code: preparation, one round of stabilizer measurement, final measurement.

The same functions serve every code in a circuit: the La-cross and the unrotated surface code (USC) of the
gadget, which is the La-cross with k = 1. Each Geometry knows the stim index from which its qubits start, so
several codes coexist in one circuit.

Detectors are written through the measurement record (measurement_record.py), which maps "the block of X/Z
ancillas of this code in its last round" to absolute measurement positions. Two consequences:
  - measurements of other codes made in between do not shift the detectors;
  - correlations introduced by a transversal gate (annotated with record.correlate by whoever applies the gate)
    are added automatically to the next detectors of the affected code.
The observable is not written here: it depends on the protocol, and each main writes it with record.targets.

A DETECTOR declares that the parity of the listed measurements is 0 in the absence of errors.
"""
from typing import List

import stim

from .geometry import Geometry
from .measurement_record import MeasurementRecord
from .noise import CircuitParameters

# ---- Order of the CNOTs in a round -------------------------------------------------------------------------
# First all the Z stabilizers (6 steps, one per direction), then all the X ones (6 steps); each step is followed
# by a TICK. The "k-" directions exist only if k > 1 (with k = 1, i.e. the surface code, 4 steps per type remain).
Z_ORDER = ["k-up", "k-right", "down", "left", "up", "right"]     # Z ancilla target, data qubit control
X_ORDER = ["k-down", "k-left", "up", "right", "down", "left"]    # X ancilla control, data qubit target
#
# Why this order measures exactly the stabilizers:
#   1. in a step no qubit takes part in two CNOTs: every ancilla has at most one link per direction, and a data
#      qubit is reached by at most one ancilla per direction;
#   2. ancillas of the same type always commute (their CNOTs act on the data qubits with the same role), so the
#      order of the directions inside the Z block or inside the X block does not change the measured operators;
#   3. the Z block ends before the X block begins, so an X ancilla and a Z ancilla that overlap (they always
#      share 2 data qubits) never interleave and their relative order never matters.
#      (If X and Z steps alternated, on both shared data qubits the X would have to arrive before the Z, or
#      after it on both; separating the blocks satisfies this by construction.)
# Checks with stim:
#   - the detectors are deterministic (the DEM is built without allow_gauge_detectors);
#   - the circuit distance equals d (search_for_undetectable_logical_errors): "hook" errors (an ancilla error
#     mid-round that propagates to several data qubits) do not lower it. All orders of the directions inside
#     the blocks were tried: none lowers the distance for n = 5, 6, 8.


def add_code(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, record: MeasurementRecord,
             basis: str = "Z") -> None:
    """Add the qubit coordinates of a code and its initial resets to the circuit (without TICK).

    Args:
        geometry: geometry of the code (La-cross or surface code of the gadget).
        circuit: circuit to extend.
        errors: noise model (noise of the resets).
        record: measurement record of the circuit; it stores the preparation basis, which decides the detectors
            of the first round.
        basis: preparation basis of the data qubits, "Z" -> |0...0>, "X" -> |+...+>. Ancillas always start in |0>.
    """
    # QUBIT_COORDS only annotate the circuit (for drawing and reading it); they change neither the state nor the
    # DEM. Qubits are listed from top to bottom and from left to right: the key (-y, x) sorts by decreasing y
    # and, for equal y, by increasing x.
    sort_key = lambda item: (-item[1][1], item[1][0])
    for q, (x, y) in sorted(geometry.data_positions.items(), key=sort_key):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_data_conversion(q)], [x, y])
    for q, (x, y) in sorted(geometry.measure_x_positions.items(), key=sort_key):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_x_conversion(q)], [x, y])
    for q, (x, y) in sorted(geometry.measure_z_positions.items(), key=sort_key):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_z_conversion(q)], [x, y])

    # noisy resets: data qubits in the chosen basis, ancillas in |0> (the X ones go to |+> with H inside the round)
    errors.append_reset(circuit, data_qubits(geometry), basis=basis)
    errors.append_reset(circuit, x_ancillas(geometry), basis="Z")
    errors.append_reset(circuit, z_ancillas(geometry), basis="Z")
    record.prepared(geometry, basis)


def data_qubits(geometry: Geometry) -> List[int]:
    """Return the stim indices of all the data qubits, in order of local index (P .. P+Nd-1)."""
    return [geometry.index_data_conversion(q) for q in geometry.data_positions]


def x_ancillas(geometry: Geometry) -> List[int]:
    """Return the stim indices of all the X ancillas, in order of local index (P+Nd .. P+Nd+NX-1)."""
    return [geometry.index_measure_x_conversion(q) for q in geometry.measure_x_positions]


def z_ancillas(geometry: Geometry) -> List[int]:
    """Return the stim indices of all the Z ancillas, in order of local index (P+Nd+NX .. P+Nd+NX+NZ-1)."""
    return [geometry.index_measure_z_conversion(q) for q in geometry.measure_z_positions]


def measure_stabilizers(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                        record: MeasurementRecord) -> None:
    """Append the gates of one round that measure all the stabilizers of a code (without detectors).

    1. Z stabilizers: for every direction of Z_ORDER, CNOT data qubit -> Z ancilla, then TICK;
    2. X stabilizers: H on the X ancillas, for every direction of X_ORDER CNOT X ancilla -> data qubit, H, TICK;
    3. measurement and reset of all the ancillas: first the NX X ancillas, then the NZ Z ancillas (both blocks
       are stored in the record).
    Why this order measures exactly the stabilizers: see the comment above Z_ORDER.

    Args:
        geometry: geometry of the code.
        circuit: circuit to extend.
        errors: noise model (CNOTs, measurements, resets).
        record: measurement record of the circuit.
    """
    k_present = geometry.k > 1      # the "k-" links exist only if k > 1 (with k = 1: surface code)
    # 1. Z stabilizers: every Z ancilla accumulates the (Z) parity of its data qubits.
    #    One step per direction; all the CNOTs of a direction are in the same layer (between two TICKs).
    for direction in Z_ORDER:
        if direction.startswith("k-") and not k_present:
            continue
        for q, links in geometry.measure_z_links.items():          # q = Z ancilla (local index)
            for data, d in links:
                if d == direction:
                    errors.append_CNOT_depolarization(
                        circuit, [geometry.index_data_conversion(data), geometry.index_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])
    # 2. X stabilizers: ancilla in |+> (H), CNOT ancilla -> data qubit, H again to read in the X basis
    circuit.append_operation("H", x_ancillas(geometry))
    circuit.append_operation("TICK", [])
    for direction in X_ORDER:
        if direction.startswith("k-") and not k_present:
            continue
        for q, links in geometry.measure_x_links.items():          # q = X ancilla (local index)
            for data, d in links:
                if d == direction:
                    errors.append_CNOT_depolarization(
                        circuit, [geometry.index_measure_x_conversion(q), geometry.index_data_conversion(data)])
        circuit.append_operation("TICK", [])
    circuit.append_operation("H", x_ancillas(geometry))
    circuit.append_operation("TICK", [])
    # 3. measurement and reset of the ancillas (in Z): first the NX X ancillas, then the NZ Z ancillas
    errors.append_measure_reset(circuit, x_ancillas(geometry))
    record.measured(geometry, "X", circuit)
    errors.append_measure_reset(circuit, z_ancillas(geometry))
    record.measured(geometry, "Z", circuit)


def _detector(circuit: stim.Circuit, record: MeasurementRecord, positions: List[int],
              coordinates: List[float]) -> None:
    """Append a DETECTOR on the measurements at the given absolute positions of the record.

    Args:
        circuit: circuit to extend.
        record: measurement record, which converts absolute positions into stim rec targets.
        positions: absolute indices of the measurements in the circuit.
        coordinates: detector coordinates (x, y, round).
    """
    circuit.append_operation("DETECTOR", record.rec(circuit, positions), coordinates)


def ldpc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, record: MeasurementRecord,
                   round: int) -> stim.Circuit:
    """Append one error-correction round of a code: stabilizer measurement and detectors.

    Detectors (coordinates (x, y, round) of the ancilla):
      - first round of the code: only the stabilizers of the preparation basis (data qubits in |0> -> the Z ones
        are +1; data qubits in |+> -> the X ones are +1); the others are random;
      - following rounds: every ancilla compared with its previous measurement, plus the measurements of the same
        or another code that a gate applied in between has correlated with it (record.correlate).
    The measurement positions come from the record, so measurements of other codes made in between do not matter.

    Args:
        geometry: geometry of the code.
        circuit: circuit to extend.
        errors: noise model (CNOTs, measurements, resets).
        record: measurement record of the circuit.
        round: time coordinate of the detectors (number of the round).

    Returns:
        The same circuit, extended by one round.

    Raises:
        RuntimeError: if a gate correlated this code's stabilizers before its first round.
    """
    before = {block: record.block(geometry, block) for block in "XZ"}     # previous measurements (None at 1st round)
    measure_stabilizers(geometry, circuit, errors, record)
    now = {block: record.block(geometry, block) for block in "XZ"}
    extra = {block: record.take_correlations(geometry, block) for block in "XZ"}
    positions = {"X": geometry.measure_x_positions, "Z": geometry.measure_z_positions}
    if before["X"] is None:
        # first round: only the stabilizers of the preparation basis are deterministic
        if extra["X"] or extra["Z"]:
            raise RuntimeError("correlations of a gate before the first round of the code (unforeseen case)")
        block = record.basis(geometry)
        for q, (x, y) in positions[block].items():
            _detector(circuit, record, [now[block] + q], [x, y, round])
    else:
        # following rounds: every stabilizer must give the same value as the previous measurement
        for block in "XZ":
            for q, (x, y) in positions[block].items():
                _detector(circuit, record, [now[block] + q, before[block] + q] + extra[block].get(q, []),
                          [x, y, round])
    return circuit


def ldpc_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                            record: MeasurementRecord, round: int, basis: str = "Z") -> stim.Circuit:
    """Measure all the data qubits of a code destructively and append the last detectors.

    Every stabilizer of the measurement basis, reconstructed from the measured data qubits, is compared with the
    last measurement of its ancilla, plus the measurements correlated by a gate applied in between
    (record.correlate). The observable is written by the main.

    Args:
        geometry: geometry of the code.
        circuit: circuit to close.
        errors: noise model (measurements).
        record: measurement record of the circuit (it stores the data-qubit measurements, used by the observable).
        round: time coordinate of the final detectors.
        basis: basis of the measurement of the data qubits ("Z": detectors on the Z stabilizers; "X": on the X ones).

    Returns:
        The same circuit, with the measurement of the data qubits.

    Raises:
        RuntimeError: if correlations of a gate are pending on the stabilizers of the other basis, which this
            measurement cannot check.
    """
    other = "X" if basis == "Z" else "Z"
    if record.pending(geometry, other):
        raise RuntimeError(f"measurement in {basis}: the correlations of a gate on the {other} stabilizers "
                           "would be lost")
    errors.append_measure(circuit, data_qubits(geometry), basis)
    record.measured(geometry, "data", circuit)
    data_measurements, ancillas = record.block(geometry, "data"), record.block(geometry, basis)
    extra = record.take_correlations(geometry, basis)
    if basis == "Z":
        positions, links = geometry.measure_z_positions, geometry.measure_z_links
    else:
        positions, links = geometry.measure_x_positions, geometry.measure_x_links
    for q, (x, y) in positions.items():
        reconstructed = [data_measurements + data for data, _ in links[q]]     # the stabilizer rebuilt from data
        _detector(circuit, record, reconstructed + [ancillas + q] + extra.get(q, []), [x, y, round])
    circuit.append_operation("TICK", [])
    return circuit
