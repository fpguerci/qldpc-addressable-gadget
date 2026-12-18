"""Layer 1 - linear algebra over GF(2) (sums modulo 2), without circuits.

  - row_basis: a basis, by Gaussian elimination, of the rows of a matrix, which remembers which rows
    each element is made of;
  - row_combination: which rows of the matrix, summed (XOR), give exactly a given vector.

Used by the La-cross and by the gadget to answer "is this vector in the row space of H? with which rows?".
For the La-cross the rows of H are independent (H is banded), so the combination, if it exists,
is unique.
"""
from typing import Dict, FrozenSet, List, Optional, Tuple

import numpy as np

Base = Dict[int, Tuple[np.ndarray, FrozenSet[int]]]   # position of the first 1 -> (reduced vector, rows used)


def row_basis(h: np.ndarray) -> Base:
    """Build a basis (Gaussian elimination) of the space spanned by the rows of h.

    Each row is reduced against the basis built so far (XOR with the element that has the same first 1) until
    it either vanishes (it depends on earlier rows) or has a new first 1 (it enters the basis). Every basis
    element is indexed by the position of its first 1 and remembers which rows of h, summed, give it.

    Args:
        h: 0/1 matrix (rows = vectors).

    Returns:
        Dictionary: position of the first 1 -> (reduced vector, frozenset of row indices of h).
    """
    h = np.asarray(h, dtype=int) % 2
    basis: Base = {}
    for i in range(h.shape[0]):
        v, rows = h[i].copy(), frozenset({i})
        while v.any():
            lead = int(np.nonzero(v)[0][0])
            if lead in basis:                       # cancel the first 1 with the basis element that has it
                bv, brows = basis[lead]
                v = v ^ bv
                rows = rows ^ brows
            else:                                   # new first 1: enters the basis
                basis[lead] = (v, rows)
                break
    return basis


def row_combination(basis: Base, v: np.ndarray) -> Optional[List[int]]:
    """Find the rows of the matrix behind `basis` whose sum modulo 2 is exactly v.

    v is reduced against the basis as in row_basis; the rows used along the way are accumulated (XOR of sets).
    If at some point the first 1 of v has no basis element, v is not in the row space.

    Args:
        basis: result of row_basis(h).
        v: target 0/1 vector.

    Returns:
        Row indices in increasing order (empty list if v = 0); None if v is not a sum of rows.
    """
    v = np.asarray(v, dtype=int) % 2
    rows: FrozenSet[int] = frozenset()
    while v.any():
        lead = int(np.nonzero(v)[0][0])
        if lead not in basis:
            return None
        bv, brows = basis[lead]
        v = v ^ bv
        rows = rows ^ brows
    return sorted(rows)
