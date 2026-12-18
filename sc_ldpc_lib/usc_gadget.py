"""Layer 3 - USC gadget: the unrotated surface code used for the logical gates on the La-cross (H, XY, S).

The gadget is an unrotated surface code (USC) of distance d = distance of the La-cross, connected to the La-cross
by transversal CNOTs and CZs. Row i of USC is linked to the i-th of the d disjoint copies of a logical operator of
the La-cross. Every protocol uses the same pieces:

  [C] logical_copies: the d disjoint copies of the logical X and Z operators of a logical qubit of the La-cross;
      order_copies: the order in which the copies go on the rows of USC (row i of USC -> copy i);
  [D] usc_geometry: USC is the La-cross with k = 1 and n = d (Geometry.from_matrix(d, 1, ...)), placed in the
      circuit after the qubits of the La-cross and drawn above it;
  [E], [F] build_cnot / build_cz: the links of a transversal CNOT / CZ USC -> La-cross (labels E) and the
      correlations between stabilizers of the two codes that the detectors after that gate must include
      (labels F). These labels are used throughout the package:
      CNOT  E.1  main qubits of row i of USC -> X copy i (main lattice of the La-cross)
            E.2  secondary qubits of USC -> secondary qubits of the La-cross, chosen so that after the CNOT every
                 X plaquette of USC is an exact product of X stabilizers of the La-cross
            F.4  X plaquette of USC         <- X stabilizers of the La-cross
            F.1  Z stabilizer of La-cross   <- Z stabilizers of USC
      CZ    E.1  main qubits of row i of USC -> Z copy i
            E.3  secondary qubits, like E.2 but with the Z stabilizers of the La-cross
            F.3  X plaquette of USC         <- Z stabilizers of the La-cross
            F.2  X stabilizer of La-cross   <- Z stabilizers of USC
      cnot_usc_lpdc / cz_usc_lpdc: the gates in the circuit, with their noise; they store the F correlations in
      the measurement record, and the next round of each code adds them to its detectors.
  A transversal CNOT and a transversal CZ are independent: with several gates (XY: CNOT on q2, CNOT on q1, CZ on
  q1) each one has its own links and correlations, and every detector uses those of the gate just applied.

Two features keep the gadget small and fast to build:
  1. ordering of the copies (order_copies): the X and Z copies of a logical qubit are paired by their position on
     the core and the pairs are ordered so that consecutive copies differ by as few rows of H as possible. A
     secondary qubit of USC is then linked to fewer qubits of the La-cross (q_l = 0: 2 instead of 4..10), hence
     fewer gates and fewer error mechanisms; the circuit distance stays d;
  2. closed form for E.2, E.3 and F (rectangle rule, see _staircase_and_rectangles): links and correlations are
     written directly, without solving GF(2) systems or propagating operators through the gate with a tableau
     (they coincide with what that generic method gives).
"""
import itertools
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

import galois
import numpy as np
import stim

from .algebra_gf2 import Base, row_basis, row_combination
from .geometry import Geometry
from .lacross import X_disjoint_representations, Z_disjoint_representations, logicalX_indices, logicalZ_indices
from .measurement_record import MeasurementRecord
from .noise import CircuitParameters

Copies = List[List[int]]     # disjoint copies of a logical operator: list of lists of data qubits of the La-cross


# ---- [C] disjoint copies of the logical operators and their order ------------------------------------------

def logical_copies(ldpc: Geometry, q_l: int) -> Tuple[Copies, Copies]:
    """Return the d disjoint copies of the logical X and of the logical Z of the logical qubit q_l.

    The qubit q_l = k*q_1 + q_2: logical X = word q_2 of the kernel of H on row q_1, logical Z = word q_1 of the
    kernel on column q_2 (as in Geometry._logical_operator). The first copy is the starting operator (the
    "seed"); the others follow the order of lacross.X/Z_disjoint_representations.

    Args:
        ldpc: geometry of the La-cross.
        q_l: index of the logical qubit.

    Returns:
        (x, z): the X copies and the Z copies, each a list of d lists of local data-qubit indices.

    Raises:
        ValueError: if the number of disjoint copies differs from the distance.
    """
    ker = galois.GF(2)(ldpc.h).null_space()
    q_1, q_2 = q_l // ldpc.k, q_l % ldpc.k
    x = X_disjoint_representations(ldpc.h, logicalX_indices(ker[q_2], q_1))
    z = Z_disjoint_representations(ldpc.h, logicalZ_indices(ker[q_1], q_2))
    if not ldpc.distance == len(x) == len(z):
        raise ValueError("The number of disjoint copies of the logical operator is not the distance of the La-cross.")
    return x, z


def _core_position(copies: Copies, other_support: set, n: int, axis: str) -> List[int]:
    """For every copy, return the point at which it crosses the support of the other logical operator.

    An X copy lies on some rows of the main lattice and the logical Z on some rows (the support of the "core"):
    they cross in a single row, whose position in the sorted core support is the "position" of the copy.
    The same holds for the Z copies, with columns.

    Args:
        copies: the copies of one logical operator.
        other_support: rows (for X copies) or columns (for Z copies) of the other logical operator.
        n: size of the main lattice (n x n).
        axis: "row" for the X copies, "column" for the Z copies.

    Returns:
        The core position of every copy, in the order of `copies` (a permutation of 0..d-1).

    Raises:
        RuntimeError: if a copy does not cross the core exactly once, or the positions are not a permutation.
    """
    t = sorted(other_support)
    positions = []
    for copy in copies:
        s = {q // n if axis == "row" else q % n for q in copy}
        common = s & set(t)
        if len(common) != 1:
            raise RuntimeError(f"X/Z pairing impossible: a copy crosses {len(common)} times instead of 1")
        positions.append(t.index(common.pop()))
    if sorted(positions) != list(range(len(copies))):
        raise RuntimeError("the positions in the core are not a permutation")
    return positions


def _costs(basis: Base, supports: List[FrozenSet[int]], n: int) -> List[List[int]]:
    """Return the matrix of step costs between copies.

    costs[a][b] is the number of rows of H whose sum turns support a into support b (10**6 if impossible). It is
    the number of rows of the La-cross secondary touched by a secondary qubit of USC in the closed form.

    Args:
        basis: row basis of H (algebra_gf2.row_basis).
        supports: for every copy, the rows (X copies) or columns (Z copies) it lies on.
        n: number of columns of H.
    """
    costs = [[0] * len(supports) for _ in supports]
    for a, sa in enumerate(supports):
        for b, sb in enumerate(supports):
            if a != b:
                v = np.zeros(n, dtype=int)
                v[list(sa ^ sb)] = 1
                rows = row_combination(basis, v)
                costs[a][b] = 10 ** 6 if rows is None else len(rows)
    return costs


def _best_order(costs: List[List[int]], start: int,
                constraint: Optional[Callable[[Tuple[int, ...]], bool]] = None) -> Tuple[int, ...]:
    """Return the order of the d elements, starting from `start`, with the cheapest bottleneck step.

    Primary key: the most expensive step as small as possible; ties are broken by the smallest sum of the steps,
    then by lexicographic order. All (d-1)! orders are enumerated (720 for d = 7).

    Args:
        costs: step costs, costs[a][b].
        start: element placed first.
        constraint: optional predicate on the order; orders for which it returns False are discarded.

    Returns:
        The best order, as a tuple of element indices.

    Raises:
        RuntimeError: if no order satisfies the constraint.
    """
    d = len(costs)
    best = None
    for rest in itertools.permutations([a for a in range(d) if a != start]):
        order = (start,) + rest
        if constraint is not None and not constraint(order):
            continue
        steps = [costs[a][b] for a, b in zip(order, order[1:])]
        key = (max(steps, default=0), sum(steps))
        if best is None or key < best[0]:
            best = (key, order)
    if best is None:
        raise RuntimeError("no order of the copies respects the constraint")
    return best[1]


def order_copies(h: np.ndarray, x: Copies, z: Optional[Copies] = None,
                 constraint: Optional[Callable[[Tuple[int, ...]], bool]] = None) -> Tuple[Copies, Optional[Copies]]:
    """Reorder the disjoint copies of a logical qubit to minimize the gadget (row i of USC -> X copy i, Z copy i).

    With x and z (the qubit receives both the CNOT and the CZ):
      1. pairing: X copy i and Z copy i must cross the core at the same position (the X copy of index i crosses
         the CZ on the same column of USC on which the Z copy of index i crosses the CNOT); without it the
         observable of the off-diagonal logical qubits is not deterministic;
      2. order of the pairs: the cost of a step is the number of rows of H between two consecutive X copies or
         between two consecutive Z copies (the larger of the two). The order with the smallest most expensive
         step is chosen, ties broken by the smallest total cost.
    With only x (the qubit receives only the CNOT, e.g. q2 in XY): only point 2, on the X copies.
    In both cases the seed stays copy 0, on row 0 of USC: the observable uses row 0 of USC and copy 0, and in the
    XY gate the cross terms between the two logical qubits cancel only this way (checked with stim: with row 0
    free the XY observable may not be deterministic). For H this costs nothing.

    The mains choose between order="optimized" (call this function) and order="paper" (keep the order of
    logical_copies). With order="paper" the gate circuits are exactly those used for the paper data, as checked
    in verification/.

    Args:
        h: parity-check matrix H of the La-cross.
        x: X copies in the order of logical_copies (the first is the seed).
        z: Z copies in the order of logical_copies, or None if the qubit receives only the CNOT.
        constraint: only with x and z. Predicate on the order, given as the tuple of the core positions of the
            copies row by row of USC; orders for which it returns False are discarded. The S gate uses it to
            require a row r holding the pair at core position d-1-r, which the fold needs (s_fold.fold_x_index).

    Returns:
        (x, z) reordered; z is None if it was not given.

    Raises:
        RuntimeError: if the copies cannot be paired, or no order satisfies the constraint.
    """
    n = h.shape[1]
    basis = row_basis(h)
    if z is None:
        order = _best_order(_costs(basis, [frozenset(q // n for q in c) for c in x], n), 0)
        return [x[a] for a in order], None
    z_rows = {q // n for q in z[0]}                # support of the core, read on the rows
    x_columns = {q % n for q in x[0]}              # support of the core, read on the columns
    pos_x = _core_position(x, z_rows, n, "row")
    pos_z = _core_position(z, x_columns, n, "column")
    if pos_x[0] != pos_z[0]:
        raise RuntimeError("the X and Z seeds do not cross at the same position of the core")
    x_by_pos = [x[pos_x.index(p)] for p in range(len(x))]
    z_by_pos = [z[pos_z.index(p)] for p in range(len(z))]
    costs_x = _costs(basis, [frozenset(q // n for q in c) for c in x_by_pos], n)
    costs_z = _costs(basis, [frozenset(q % n for q in c) for c in z_by_pos], n)
    costs = [[max(a, b) for a, b in zip(rx, rz)] for rx, rz in zip(costs_x, costs_z)]
    order = _best_order(costs, pos_x[0], constraint)     # starts from the pair of the seeds
    return [x_by_pos[a] for a in order], [z_by_pos[a] for a in order]


# ---- [D] geometry of USC ------------------------------------------------------------------------------------

def usc_geometry(ldpc: Geometry, y0: float) -> Geometry:
    """Build USC, the La-cross with k = 1 and n = d (unrotated surface code of distance d), indexed after the La-cross.

    Args:
        ldpc: geometry of the La-cross.
        y0: vertical shift of USC in the drawing (n for H and XY, n + 1 for S). It also enters the detector
            coordinates of USC, but not the error mechanisms.

    Returns:
        The Geometry of USC, whose stim indices start right after those of the La-cross.
    """
    return Geometry.from_matrix(ldpc.distance, 1, 0, first_index=ldpc.first_index + ldpc.num_qubit(), y0=y0)


# ---- [E], [F]: transversal CNOT and CZ in closed form -------------------------------------------------------

@dataclass
class TransversalCnot:
    """Transversal CNOT USC (control) -> La-cross (target), on the X copies of a logical qubit.

    All indices are local to their code; the labels refer to the module docstring.
    """
    # USC data qubit -> La-cross data qubits                                          E.1 + E.2
    cnot_data_usc_to_ldpc: Dict[int, List[int]] = field(default_factory=lambda: defaultdict(list))
    # X plaquette of USC -> X stabilizers of the La-cross                              F.4
    cnot_measure_x_usc_to_x_ldpc: Dict[int, List[int]] = field(default_factory=dict)
    # Z stabilizer of the La-cross -> Z stabilizers of USC                             F.1
    cnot_z_measure_ldpc_to_usc: Dict[int, List[int]] = field(default_factory=dict)


@dataclass
class TransversalCz:
    """Transversal CZ USC - La-cross, on the Z copies of a logical qubit.

    All indices are local to their code; the labels refer to the module docstring.
    """
    # USC data qubit -> La-cross data qubits                                          E.1 + E.3
    cz_data_usc_to_ldpc: Dict[int, List[int]] = field(default_factory=lambda: defaultdict(list))
    # X plaquette of USC -> Z stabilizers of the La-cross                              F.3
    cz_measure_x_usc_to_z_ldpc: Dict[int, List[int]] = field(default_factory=dict)
    # X stabilizer of the La-cross -> Z stabilizers of USC                             F.2
    cz_measure_x_ldpc_to_z_usc: Dict[int, List[int]] = field(default_factory=dict)


def _prefixes(sets: List[FrozenSet[int]]) -> List[FrozenSet[int]]:
    """Return the cumulative XOR (symmetric difference): out[y] = sets[0] ^ ... ^ sets[y]."""
    out, acc = [], frozenset()
    for s in sets:
        acc = acc ^ s
        out.append(acc)
    return out


def _staircase(bits: List[int]) -> List[int]:
    """Return the positions y (excluding the last bit) at which the cumulative XOR bits[0] ^ ... ^ bits[y] is 1."""
    out, acc = [], 0
    for y, b in enumerate(bits[:-1]):
        acc ^= int(b)
        if acc:
            out.append(y)
    return out


def _staircase_and_rectangles(ldpc: Geometry, copies_on: List[FrozenSet[int]], fixed: List[int]):
    """Compute the ingredients of the closed form (rectangle rule) for a family of copies.

    Rectangle rule (CNOT, W_i = rows of copy i, t = fixed columns; the CZ is the same with rows and columns
    swapped):
      - the X plaquette (p, q) of USC touches the main qubits (p, q) and (p+1, q): through the CNOT it leaves X on
        the La-cross on the rows W_p + W_{p+1} of column t_q, i.e. the X stabilizers (h, t_q) with h in
        jumps[p]  -> F.4;
      - those stabilizers also act on the secondary lattice of the La-cross, on the rectangle
        jumps[p] x (rows of H with a 1 in column t_q). Linking the secondary qubit (x, y) of USC to the rectangle
        jumps[x] x prefix[y] reproduces it exactly: the plaquette (p, q) touches the secondaries (p, q-1) and
        (p, q), and prefix[q-1] ^ prefix[q] is the required set of rows -> E.2. At the borders it works because
        the sum over all the columns t is zero (t is the support of a word of the kernel of H);
      - F.1 and F.2 (stabilizers of the La-cross seen from USC) are "staircases" along the rows of USC: _staircase.

    Args:
        ldpc: geometry of the La-cross.
        copies_on: for every copy, the rows (X copies) or the columns (Z copies) of the main lattice it lies on.
        fixed: the columns (X copies) or the rows (Z copies) common to all the copies, in increasing order.

    Returns:
        (h, jumps, prefix): h = H as an int array mod 2;
        jumps[x] = rows of H whose sum leads from copy x to copy x+1 (gamma for X, beta for Z);
        prefix[y] = XOR over j <= y of the rows of H with a 1 in column fixed[j] (ROW1 for X, ROW for Z).

    Raises:
        RuntimeError: if two consecutive copies are not equivalent modulo the rows of H.
    """
    n, d = ldpc.n, ldpc.distance
    h = np.asarray(ldpc.h, dtype=int) % 2
    basis = row_basis(h)
    jumps = []
    for x in range(d - 1):
        v = np.zeros(n, dtype=int)
        v[list(copies_on[x] ^ copies_on[x + 1])] = 1
        rows = row_combination(basis, v)
        if rows is None:
            raise RuntimeError("two copies of the logical operator are not equivalent")
        jumps.append(rows)
    column_rows = [frozenset(np.nonzero(h[:, c])[0].tolist()) for c in range(n)]
    prefix = _prefixes([column_rows[fixed[j]] for j in range(d - 1)])
    return h, jumps, prefix


def build_cnot(ldpc: Geometry, x_copies: Copies) -> TransversalCnot:
    """Compute links and correlations of the transversal CNOT USC -> La-cross on the given X copies.

    Args:
        ldpc: geometry of the La-cross.
        x_copies: the d X copies, in the order of the rows of USC.

    Returns:
        TransversalCnot with links E.1 + E.2 and correlations F.4, F.1.
    """
    n, r, d = ldpc.n, ldpc.r, ldpc.distance
    g = TransversalCnot()
    # E.1: the qubit (i, j) of USC controls the qubits j, j + d, j + 2d, ... of copy i
    for i in range(d):
        for j in range(d):
            for l in range(len(x_copies[i]) // d):
                g.cnot_data_usc_to_ldpc[i * d + j].append(x_copies[i][j + d * l])
    W = [frozenset(q // n for q in c) for c in x_copies]          # rows of every copy
    t = sorted({q % n for q in x_copies[0]})                       # columns (equal in every copy)
    h, gamma, ROW1 = _staircase_and_rectangles(ldpc, W, t)
    # F.4: X plaquette (p, q) of USC -> X stabilizers (h, t_q) of the La-cross, h in gamma(p)
    for p in range(d - 1):
        for q in range(d):
            g.cnot_measure_x_usc_to_x_ldpc[p * d + q] = sorted(hh * n + t[q] for hh in gamma[p])
    # E.2: secondary (x, y) of USC -> rectangle gamma(x) x ROW1(y) of the secondary of the La-cross.
    # The La-cross targets are scanned in increasing order, which fixes the order of the CNOTs in the circuit.
    for R in range(r):
        for C in range(r):
            for x in range(d - 1):
                for y in range(d - 1):
                    if R in gamma[x] and C in ROW1[y]:
                        g.cnot_data_usc_to_ldpc[d * d + x * (d - 1) + y].append(n * n + R * r + C)
    # F.1: Z stabilizer (row rho, kappa) of the La-cross -> Z stabilizers of USC on the row of USC of rho
    usc_row = {rho: i for i, Wi in enumerate(W) for rho in Wi}
    for rho in range(n):
        for kappa in range(r):
            i = usc_row.get(rho)
            combo = [] if i is None else [i * (d - 1) + y for y in _staircase([h[kappa, c] for c in t])]
            g.cnot_z_measure_ldpc_to_usc[rho * r + kappa] = sorted(combo)
    return g


def build_cz(ldpc: Geometry, z_copies: Copies) -> TransversalCz:
    """Compute links and correlations of the transversal CZ USC - La-cross on the given Z copies.

    The result also holds if a diagonal gate internal to USC acts before the CZ (the S fold of the S protocol):
    the X part of the USC operators, the only part that the CZ carries onto the La-cross, does not change.

    Args:
        ldpc: geometry of the La-cross.
        z_copies: the d Z copies, in the order of the rows of USC.

    Returns:
        TransversalCz with links E.1 + E.3 and correlations F.3, F.2.
    """
    n, r, d = ldpc.n, ldpc.r, ldpc.distance
    g = TransversalCz()
    # E.1: the qubit (i, j) of USC is linked to the qubits j, j + d, j + 2d, ... of copy i
    for i in range(d):
        for j in range(d):
            for l in range(len(z_copies[i]) // d):
                g.cz_data_usc_to_ldpc[i * d + j].append(z_copies[i][j + d * l])
    V = [frozenset(q % n for q in c) for c in z_copies]            # columns of every copy
    s = sorted({q // n for q in z_copies[0]})                      # rows (equal in every copy)
    h, beta, ROW = _staircase_and_rectangles(ldpc, V, s)
    # F.3: X plaquette (p, q) of USC -> Z stabilizers (s_q, j) of the La-cross, j in beta(p)
    for p in range(d - 1):
        for q in range(d):
            g.cz_measure_x_usc_to_z_ldpc[p * d + q] = sorted(s[q] * r + j for j in beta[p])
    # E.3: secondary (x, y) of USC -> rectangle ROW(y) x beta(x) of the secondary of the La-cross
    for R in range(r):
        for C in range(r):
            for x in range(d - 1):
                for y in range(d - 1):
                    if R in ROW[y] and C in beta[x]:
                        g.cz_data_usc_to_ldpc[d * d + x * (d - 1) + y].append(n * n + R * r + C)
    # F.2: X stabilizer (hh, column m) of the La-cross -> Z stabilizers of USC on the row of USC of m
    usc_column = {m: i for i, Vi in enumerate(V) for m in Vi}
    for hh in range(r):
        for m in range(n):
            i = usc_column.get(m)
            combo = [] if i is None else [i * (d - 1) + y for y in _staircase([h[hh, c] for c in s])]
            g.cz_measure_x_ldpc_to_z_usc[hh * n + m] = sorted(combo)
    return g


def cnot_usc_lpdc(ldpc: Geometry, usc: Geometry, cnot: TransversalCnot, circuit: stim.Circuit,
                  errors: CircuitParameters, record: MeasurementRecord) -> stim.Circuit:
    """Append the transversal CNOT USC (control) -> La-cross (target), with its noise, then TICK.

    The rows of USC act on the disjoint copies of the logical X: the gate transfers the logical X of USC into the
    La-cross. A USC qubit may control several La-cross qubits: the CNOTs follow the order of the links.
    Correlations stored for the next detectors (with measurements made before the gate):
      F.4  X plaquette of USC        with the X stabilizers of the La-cross;
      F.1  Z stabilizer of La-cross  with the Z stabilizers of USC.

    Args:
        ldpc: geometry of the La-cross.
        usc: geometry of USC.
        cnot: links and correlations (build_cnot).
        circuit: circuit to extend.
        errors: noise model (two-qubit depolarization after each CNOT).
        record: measurement record, where the correlations are stored.

    Returns:
        The same circuit, extended by the gate.
    """
    for u, targets in cnot.cnot_data_usc_to_ldpc.items():
        for l in targets:
            errors.append_CNOT_depolarization(circuit, [usc.index_data_conversion(u), ldpc.index_data_conversion(l)])
    circuit.append_operation("TICK", [])
    record.correlate(usc, "X", cnot.cnot_measure_x_usc_to_x_ldpc, ldpc, "X")
    record.correlate(ldpc, "Z", cnot.cnot_z_measure_ldpc_to_usc, usc, "Z")
    return circuit


def cz_usc_lpdc(ldpc: Geometry, usc: Geometry, cz: TransversalCz, circuit: stim.Circuit,
                errors: CircuitParameters, record: MeasurementRecord) -> stim.Circuit:
    """Append the transversal CZ USC - La-cross, with its noise, then TICK.

    The rows of USC act on the disjoint copies of the logical Z: the gate transfers the logical Z of USC into the
    La-cross.
    Correlations stored for the next detectors (with measurements made before the gate):
      F.3  X plaquette of USC        with the Z stabilizers of the La-cross;
      F.2  X stabilizer of La-cross  with the Z stabilizers of USC.

    Args:
        ldpc: geometry of the La-cross.
        usc: geometry of USC.
        cz: links and correlations (build_cz).
        circuit: circuit to extend.
        errors: noise model (two-qubit depolarization after each CZ).
        record: measurement record, where the correlations are stored.

    Returns:
        The same circuit, extended by the gate.
    """
    for u, targets in cz.cz_data_usc_to_ldpc.items():
        for l in targets:
            errors.append_CZ_depolarization(circuit, [usc.index_data_conversion(u), ldpc.index_data_conversion(l)])
    circuit.append_operation("TICK", [])
    record.correlate(usc, "X", cz.cz_measure_x_usc_to_z_ldpc, ldpc, "Z")
    record.correlate(ldpc, "X", cz.cz_measure_x_ldpc_to_z_usc, usc, "Z")
    return circuit
