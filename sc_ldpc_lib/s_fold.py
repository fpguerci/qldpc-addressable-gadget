"""Layer 3 - the folds of the S gate: fold-transversal S inside USC and fold-transversal S-dagger on the La-cross.

The S gate is done by teleportation: USC (in |+>) receives a fold-transversal S gate, which brings it to |+i>; the
transversal CZ (usc_gadget.build_cz) transfers the state onto the La-cross; at the end a fold-transversal S-dagger
on the La-cross brings the state back to an eigenstate of logical X, which the final measurement in X can read.

  - build_usc_fold / usc_internal_s_gate: the fold on USC. Reflection with respect to the antidiagonal of USC
    (the qubit in row i, column j goes to row d-1-j, column d-1-i, both on the main lattice and on the
    secondary): CZ between every qubit and its mirror, S on the qubits on the axis, CZ between every X ancilla and
    the Z ancilla that is its image (the ancillas are freshly reset, so these CZs are logically inert; they are
    there for the noise).
    s_gate_measure_x_to_z: after the fold, every X plaquette of USC also has a Z part (the mirrors of its qubits,
    plus its qubits on the axis). It is computed with a direct rule: X on a qubit with a mirror leaves Z on the
    mirror (CZ), X on a qubit on the axis also leaves Z on the qubit itself (S: X -> Y). That Z part is then
    written as a product of Z stabilizers of USC, to be included in the plaquette's next detector; since the Z
    stabilizers of USC are independent, the combination is unique;
  - fold_x_index: which copy x of the logical X is read at the end (together with row x of USC);
  - fold_sdag_lacross / lacross_fold_correlations: the S-dagger fold on the La-cross (transposition (a, b) <-> (b, a)
    on both lattices) and the correlations that the detectors of the final measurement need because of it.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import stim

from .algebra_gf2 import row_basis, row_combination
from .usc_gadget import Copies, TransversalCz
from .geometry import Geometry
from .measurement_record import MeasurementRecord
from .noise import CircuitParameters

# Noise of the two folds (single-qubit gates are always noiseless in this noise model):
#   - S fold on USC (usc_internal_s_gate): part of the logical gate under study, so its CZs are noisy;
#   - S-dagger fold on the La-cross (fold_sdag_lacross): it only rotates the output state into an eigenstate of the
#     readout basis, so that the observable is deterministic; it is not part of the gate, so its CZs are ideal and
#     the logical error rate measures the noise of the S gate alone.
NOISY_LACROSS_FOLD = False


@dataclass
class UscFold:
    """The fold-transversal S gate inside USC (local indices of USC)."""
    S_gate_control_target_pairs: List[Tuple[int, int]] = field(default_factory=list)   # CZ between mirrored data
    S_gate_single: List[int] = field(default_factory=list)                             # data on the axis: S
    S_gate_ancilla_pairs: List[Tuple[int, int]] = field(default_factory=list)          # CZ X ancilla - Z ancilla
    s_gate_measure_x_to_z: Dict[int, List[int]] = field(default_factory=dict)          # X plaquette -> Z of USC


def build_usc_fold(usc: Geometry, y0: float) -> UscFold:
    """Compute the pairs, the qubits on the axis and the correlations of the fold-transversal S gate on USC.

    Args:
        usc: geometry of USC.
        y0: the vertical shift with which USC was drawn (usc_geometry): the axis of the fold in the drawing is
            y = x + y0, and the mirror of (x, y) is (y - y0, x + y0).

    Returns:
        UscFold with the CZ pairs, the S qubits and, for every X plaquette, the Z stabilizers of USC that its
        next detector must include.

    Raises:
        RuntimeError: if an ancilla lies on the axis, or the Z part of an X plaquette is not a product of Z
            stabilizers.
    """
    f = UscFold()
    data = {pos: q for q, pos in usc.data_positions.items()}
    z_ancillas = {pos: q for q, pos in usc.measure_z_positions.items()}
    # data qubits, in order of index: above the axis = control (paired with its mirror), on the axis = S
    for q, (x, y) in usc.data_positions.items():
        if y > x + y0:
            f.S_gate_control_target_pairs.append((q, data[(y - y0, x + y0)]))
        elif y == x + y0:
            f.S_gate_single.append(q)
    # ancillas: the mirror of an X ancilla is always a Z ancilla (no ancilla lies on the axis)
    for q, (x, y) in list(usc.measure_x_positions.items()) + list(usc.measure_z_positions.items()):
        if y == x + y0:
            raise RuntimeError("an ancilla of USC lies on the axis of the fold (unforeseen case)")
    for q, (x, y) in usc.measure_x_positions.items():
        if (y - y0, x + y0) in z_ancillas:
            f.S_gate_ancilla_pairs.append((q, z_ancillas[(y - y0, x + y0)]))
    # correlations: the Z part of an X plaquette after the fold, written as a combination of Z stabilizers
    Nd = len(usc.data_positions)
    mirror = {}
    for c, t in f.S_gate_control_target_pairs:
        mirror[c], mirror[t] = t, c
    on_axis = set(f.S_gate_single)
    z_keys = list(usc.measure_z_links)
    z_matrix = np.zeros((len(z_keys), Nd), dtype=int)
    for i, s in enumerate(z_keys):
        for data_qubit, _ in usc.measure_z_links[s]:
            z_matrix[i, data_qubit] = 1
    basis = row_basis(z_matrix)
    for s, links in usc.measure_x_links.items():
        z_part = np.zeros(Nd, dtype=int)
        for data_qubit, _ in links:
            if data_qubit in mirror:            # CZ: X on the data qubit leaves Z on its mirror
                z_part[mirror[data_qubit]] ^= 1
            if data_qubit in on_axis:           # S: X becomes Y, i.e. also Z on the data qubit itself
                z_part[data_qubit] ^= 1
        rows = row_combination(basis, z_part)
        if rows is None:
            raise RuntimeError(f"fold of USC: the X plaquette {s} is not a combination of Z stabilizers")
        f.s_gate_measure_x_to_z[s] = [z_keys[i] for i in rows]
    return f


def usc_internal_s_gate(usc: Geometry, fold: UscFold, circuit: stim.Circuit, errors: CircuitParameters,
                        record: MeasurementRecord) -> stim.Circuit:
    """Append the fold-transversal S gate on USC, which prepares |+i> = S|+> on the logical qubit of USC.

    Gates: noisy CZs between mirrored data qubits and between mirrored X-Z ancillas, TICK, S on the data qubits on
    the axis, TICK. It stores in the record the correlation for the next round of USC: every X plaquette with the
    Z stabilizers of USC measured before the fold.

    Args:
        usc: geometry of USC.
        fold: the fold (build_usc_fold).
        circuit: circuit to extend.
        errors: noise model (two-qubit depolarization after each CZ).
        record: measurement record of the circuit.

    Returns:
        The same circuit, extended by the fold.
    """
    for c, t in fold.S_gate_control_target_pairs:
        errors.append_CZ_depolarization(circuit, [usc.index_data_conversion(c), usc.index_data_conversion(t)])
    for ax, az in fold.S_gate_ancilla_pairs:
        errors.append_CZ_depolarization(circuit,
                                        [usc.index_measure_x_conversion(ax), usc.index_measure_z_conversion(az)])
    circuit.append_operation("TICK", [])
    for q in fold.S_gate_single:
        circuit.append_operation("S", usc.index_data_conversion(q))
    circuit.append_operation("TICK", [])
    record.correlate(usc, "X", fold.s_gate_measure_x_to_z, usc, "Z")
    return circuit


def lacross_transpose(ldpc: Geometry, q: int) -> int:
    """Return the mirror of data qubit q under the fold of the La-cross: (a, b) <-> (b, a) on both lattices.

    Args:
        ldpc: geometry of the La-cross.
        q: local index of a data qubit (main lattice: q < n*n; secondary lattice: q >= n*n).
    """
    n, r = ldpc.n, ldpc.r
    if q < n * n:
        a, b = divmod(q, n)
        return b * n + a
    a, b = divmod(q - n * n, r)
    return n * n + b * r + a


def fold_x_index(ldpc: Geometry, x_copies: Copies, cz: TransversalCz) -> int:
    """Return the index x of the copy of logical X read at the end; it enters the observable with row x of USC.

    Conditions: the CZ carries logical X (copy x) onto column d-1-x of USC (the mirror of row x under the fold of
    USC), and the transpose of copy x coincides with the image on the La-cross of row x of USC.
    With the copies in the order of logical_copies such a copy exists for n = 6, 8, 11 but not for n = 5.

    Args:
        ldpc: geometry of the La-cross.
        x_copies: the X copies, in the order of the rows of USC.
        cz: the transversal CZ (build_cz) built on the Z copies in the same row order.

    Raises:
        RuntimeError: if no copy satisfies the conditions.
    """
    d = ldpc.distance
    for x, copy in enumerate(x_copies[:d]):
        copy = set(copy)
        usc_image = {u for u, qs in cz.cz_data_usc_to_ldpc.items() if len(copy & set(qs)) % 2}
        column = {i * d + (d - 1 - x) for i in range(d)}
        row_image = set()
        for u in range(x * d, x * d + d):
            row_image ^= set(cz.cz_data_usc_to_ldpc[u])
        if usc_image == column and {lacross_transpose(ldpc, q) for q in copy} == row_image:
            return x
    raise RuntimeError("no copy of logical X compatible with the fold (in the paper: n = 5 does not work)")


def fold_sdag_lacross(ldpc: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                      record: MeasurementRecord) -> stim.Circuit:
    """Append the fold-transversal S-dagger on the La-cross, after the last round and before the X readout.

    Gates: CZ between the mirror qubits (a, b) <-> (b, a) of both lattices (ideal unless NOISY_LACROSS_FOLD, see
    the comment above it), S_DAG on the diagonal of the main lattice, S on that of the secondary, TICK. It brings
    |+i> back to an eigenstate of logical X. It stores the correlation for the final measurement in X: every X
    stabilizer (c, b) with the last measurement of the Z stabilizer (b, c) (lacross_fold_correlations).

    Args:
        ldpc: geometry of the La-cross.
        circuit: circuit to extend.
        errors: noise model (used only if NOISY_LACROSS_FOLD).
        record: measurement record of the circuit.

    Returns:
        The same circuit, extended by the fold.
    """
    n, r = ldpc.n, ldpc.r
    pairs = []
    for q in sorted(ldpc.data_positions):
        t = lacross_transpose(ldpc, q)
        if q < t:
            pairs += [ldpc.index_data_conversion(q), ldpc.index_data_conversion(t)]
    if NOISY_LACROSS_FOLD:
        errors.append_CZ_depolarization(circuit, pairs)
    else:
        circuit.append_operation("CZ", pairs)
    circuit.append_operation("S_DAG", [ldpc.index_data_conversion(a * n + a) for a in range(n)])
    circuit.append_operation("S", [ldpc.index_data_conversion(n * n + b * r + b) for b in range(r)])
    circuit.append_operation("TICK", [])
    record.correlate(ldpc, "X", lacross_fold_correlations(ldpc), ldpc, "Z")
    return circuit


def lacross_fold_correlations(ldpc: Geometry) -> Dict[int, List[int]]:
    """Return the correlations that the S-dagger fold adds to the final X detectors of the La-cross.

    The fold sends the X stabilizer (c, b) to X (c, b) * Z (b, c), so its final detector also contains the last
    measurement of the Z ancilla (b, c).

    Args:
        ldpc: geometry of the La-cross.

    Returns:
        X ancilla -> [Z ancilla] (local indices; fold_sdag_lacross stores them in the record).
    """
    n, r = ldpc.n, ldpc.r
    out = {}
    for sx in ldpc.measure_x_positions:
        c, b = divmod(sx, n)
        out[sx] = [b * r + c]
    return out
