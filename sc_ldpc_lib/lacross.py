"""Layer 1 - the La-cross code as a mathematical object (no circuits).

  - matrix_generator: the classical parity-check matrix H, (n-k) x n, rows = vector (1,1,0,..,1 at k,..) rotated;
  - hypergraph_product: the matrices Hx, Hz of the quantum code (Tillich-Zemor hypergraph product);
  - lacross_distance: the distance from the closed formula of the La-cross;
  - logicalX_indices / logicalZ_indices: the data qubits a logical operator acts on;
  - X_disjoint_representations / Z_disjoint_representations: d copies of the same logical operator on
    disjoint qubits (needed by the transversal gates with the gadget). They are found with a GF(2)
    membership test on low-weight candidates, without enumerating the 2^r combinations of rows of H.

Data-qubit convention: the n*n qubits of the main lattice come first, qubit (row i, column j) has index i*n + j;
the r*r qubits of the secondary lattice follow.
"""
import itertools
from typing import List, Tuple

import numpy as np

from .algebra_gf2 import row_basis, row_combination

MAX_WEIGHT = 5    # maximum weight of the copies searched for (for k = 2 small weights are enough)


def vector_H(n: int, k: int) -> List[int]:
    """Return the first row of the parity-check matrix H of the La-cross.

    Args:
        n: length of the classical code (number of columns of H).
        k: position of the third one (the La-cross parameter k; in the paper k = 2).

    Returns:
        List of n 0/1 integers with the ones at positions 0, 1 and k.

    Example n = 6, k = 2:  [1, 1, 1, 0, 0, 0]   (0, 1 and k=2 are neighbours)
            n = 6, k = 3:  [1, 1, 0, 1, 0, 0]
    """
    c = [0] * n
    c[0] = 1
    c[1] = 1
    if 0 <= k < n:          # safeguard: with k outside 0..n-1 the row has only the two ones at 0 and 1
        c[k] = 1
    return c


def matrix_generator(n: int, k: int) -> np.ndarray:
    """Build the classical parity-check matrix H of the La-cross.

    Each row is vector_H rotated by one position with respect to the previous one. The rotations never
    wrap around (the last row has its rightmost one at n-1), so H is not a "true" circulant: it is the
    banded part of the circulant.

    Args:
        n: number of columns (bits of the classical code).
        k: La-cross parameter.

    Returns:
        Numpy array of integers, shape (n-k) x n.

    Example n = 5, k = 2 (r = 3 rows):
        [1 1 1 0 0]
        [0 1 1 1 0]
        [0 0 1 1 1]
    """
    c = vector_H(n, k)
    matrix = np.zeros((n - k, n), dtype=int)
    for i in range(n - k):
        matrix[i] = np.roll(c, i)       # row i = first row shifted i places to the right
    return matrix


def hypergraph_product(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build the check matrices of the quantum code from H with the hypergraph product.

        Hx = [ H (x) I_n  |  I_r (x) H^T ]        rows: n*r X checks
        Hz = [ I_n (x) H  |  H^T (x) I_r ]        rows: n*r Z checks

    Args:
        H: classical r x n parity-check matrix (0/1).

    Returns:
        (Hx, Hz): two uint8 arrays of shape (n*r) x (n*n + r*r), modulo 2.
        Columns = data qubits: first the n*n of the main lattice, then the r*r of the secondary one.
        Row i of Hx = data qubits touched by X ancilla number i (same for Hz and the Z ancillas).
    """
    H = np.asarray(H) % 2
    r, n = H.shape
    I_n = np.eye(n, dtype=np.uint8)
    I_r = np.eye(r, dtype=np.uint8)
    # (x) above is np.kron; the two column blocks (main lattice | secondary lattice) are concatenated side by side
    Hx = np.concatenate([np.kron(H, I_n), np.kron(I_r, H.T)], axis=1) % 2
    Hz = np.concatenate([np.kron(I_n, H), np.kron(H.T, I_r)], axis=1) % 2
    return Hx.astype(np.uint8), Hz.astype(np.uint8)


def lacross_distance(n: int, k: int) -> int:
    """Return the distance of the La-cross code from its closed formula.

    The formula depends on the period of the kernel words of H (k^2 - 1 for k even, k^2 - k + 1 for k odd)
    and holds when n is a multiple of the period, or a multiple of the period plus k.

    Args:
        n: size of the classical code.
        k: La-cross parameter.

    Returns:
        The distance d (integer). For k = 2: d = 3, 4, 5, 7 for n = 5, 6, 8, 11.
        For k = 1 (surface code): d = n.

    Raises:
        ValueError: if n and k do not give logical operators all of the same length (n outside the two cases
            above).
    """
    if k == 1:
        # H = repetition code [n, 1, n]: the hypergraph product is the surface code of distance n.
        # (The odd-k formula below would give 0, because k^2 + 4k - 5 = 0.)
        return n
    if k % 2 == 0:
        # k even: the period is k^2 - 1 (for k = 2: 3)
        s = int(n / (k**2 - 1))
        if n % (k**2 - 1) == 0:                     # n multiple of the period
            return int(s * (k**2 + 6 * k - 8) / 4)
        if (n - k) % (k**2 - 1) == 0:               # n = multiple of the period + k
            return int(s * (k**2 + 6 * k - 8) / 4) + 1
    else:
        # k odd: the period is k^2 - k + 1
        s = int(n / (k**2 - k + 1))
        if n % (k**2 - k + 1) == 0:
            return int(s * (k**2 + 4 * k - 5) / 4)
        if (n - k) % (k**2 - k + 1) == 0:
            return int(s * (k**2 + 4 * k - 5) / 4) + 1
    raise ValueError("n and k do not guarantee the same length of the operators.")


def logicalX_indices(v: np.ndarray, i: int) -> List[int]:
    """Return the data qubits a logical X operator acts on.

    The logical X is the word v of the kernel of H placed on row i of the main lattice
    (the qubit in row i, column j has index i*n + j).

    Args:
        v: word of the kernel of H (length n, 0/1).
        i: row of the main lattice (0 .. n-1).

    Returns:
        List of the indices of the data qubits (main lattice only).
    """
    n = v.size
    return [i * n + j for j in range(n) if v[j] == 1]


def logicalZ_indices(v: np.ndarray, j: int) -> List[int]:
    """Return the data qubits a logical Z operator acts on.

    The logical Z is the word v of the kernel of H placed on column j of the main lattice
    (the qubit in row i, column j has index i*n + j).

    Args:
        v: word of the kernel of H (length n, 0/1).
        j: column of the main lattice (0 .. n-1).

    Returns:
        List of the indices of the data qubits (main lattice only).
    """
    n = v.size
    return [i * n + j for i in range(n) if v[i] == 1]


def _disjoint_representations(h: np.ndarray, position: int, max_weight: int = MAX_WEIGHT) -> List[List[int]]:
    """Find the rows (for X) or columns (for Z) of the main lattice that carry disjoint copies of a logical.

    Common part of X_disjoint_representations and Z_disjoint_representations.
    An equivalent copy of the operator lies on the set S of rows (columns) if the vector e_S + e_position
    is a sum of rows of H (i.e. S is obtained from {position} by adding stabilizers).
    Instead of enumerating all the 2^r sums of rows of H, the sets S of low weight are tried, from weight 1
    upwards, checking membership with a GF(2) reduction: cost ~ n^weight instead of 2^r.

    Order: by weight of S, and at equal weight by the combination of rows of H (read as a binary number,
    row i = bit i); starting from {position}, the sets disjoint from all the copies already taken are kept in
    that order. The search stops at the first weight >= 2 that adds no new copy, or at max_weight.

    Args:
        h: classical parity-check matrix H (r x n).
        position: row (for X) or column (for Z) of the starting logical operator.
        max_weight: largest size of S that is tried.

    Returns:
        List of sets of rows (columns), each in increasing order; the first one is [position].
    """
    h = np.asarray(h, dtype=int) % 2
    n = h.shape[1]
    basis = row_basis(h)
    e = np.zeros(n, dtype=int)
    e[position] = 1
    chosen, used = [[position]], {position}
    for weight in range(1, max_weight + 1):
        candidates = []
        for S in itertools.combinations(range(n), weight):
            if used.intersection(S):                     # includes the case position in S
                continue
            u = np.zeros(n, dtype=int)
            u[list(S)] = 1
            rows = row_combination(basis, u ^ e)
            if rows is not None:
                candidates.append((sum(1 << i for i in rows), S))
        candidates.sort()                                # at equal weight: increasing combination of rows
        added = 0
        for _, S in candidates:
            if not used.intersection(S):
                chosen.append(list(S))
                used.update(S)
                added += 1
        if weight >= 2 and added == 0:                   # no new copy at this weight: done
            break
    return chosen


def X_disjoint_representations(h: np.ndarray, logical_op: List[int]) -> List[List[int]]:
    """Return disjoint copies of a logical X of the La-cross (all equivalent up to stabilizers).

    The logical X lies on a row of the main lattice; the copies lie on other rows (or sets of rows), with
    the same column pattern. The number of copies is the distance d.

    Args:
        h: classical parity-check matrix H.
        logical_op: data qubits of the starting logical X (from logicalX_indices).

    Returns:
        List of copies; each copy is the list of its data qubits. The first one is the starting operator.
    """
    n = h.shape[1]
    row = logical_op[0] // n                        # row of the starting operator
    shape = [q % n for q in logical_op]             # occupied columns (the same in every copy)
    return [[i * n + j for i in S for j in shape] for S in _disjoint_representations(h, row)]


def Z_disjoint_representations(h: np.ndarray, logical_op: List[int]) -> List[List[int]]:
    """Return disjoint copies of a logical Z of the La-cross (all equivalent up to stabilizers).

    The logical Z lies on a column of the main lattice; the copies lie on other columns (or sets of columns),
    with the same row pattern. The number of copies is the distance d.

    Args:
        h: classical parity-check matrix H.
        logical_op: data qubits of the starting logical Z (from logicalZ_indices).

    Returns:
        List of copies; each copy is the list of its data qubits. The first one is the starting operator.
    """
    n = h.shape[1]
    column = logical_op[0] % n                      # column of the starting operator
    shape = [q // n for q in logical_op]            # occupied rows (the same in every copy)
    return [[i * n + j for j in S for i in shape] for S in _disjoint_representations(h, column)]
