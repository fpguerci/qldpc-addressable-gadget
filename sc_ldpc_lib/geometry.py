"""Layer 2 - geometry of the La-cross code: where the qubits are, who touches whom, how they are numbered in stim.

Global numbering of the qubits in the stim circuit (P = first_index, 0 for the La-cross):
    P .. P+Nd-1               data qubits (first the n*n of the main lattice, then the r*r of the secondary one)
    P+Nd .. P+Nd+NX-1         X ancillas (one per X check, NX = n*r)
    P+Nd+NX .. P+Nd+NX+NZ-1   Z ancillas (one per Z check, NZ = n*r)
A second code in the same circuit (e.g. the surface code of the USC gadget, which is this same code with
k = 1) starts from first_index = number of qubits of the first one (num_qubit()), and can be shifted in y for the
drawing.

Coordinates: the main-lattice qubit in row i, column j sits at (x, y) = (j, n-1-i); the secondary lattice, the X
ancillas and the Z ancillas sit at half-integer offsets in between (see Geometry._positions). Each ancilla -> data
link gets a direction name ("up", "down", "left", "right", and for k > 1 the long links "k-..."), which the
circuit modules use to schedule the CNOT layers. A "1" of Hx/Hz that does not match any expected direction raises
an error instead of being dropped.
"""
from collections import defaultdict
from typing import Dict, List, Tuple

import galois
import numpy as np

from .lacross import hypergraph_product, lacross_distance, logicalZ_indices, matrix_generator

# Directions of the ancilla -> data links, as a function of the shift (dx, dy) from the measure qubit to the
# data qubit. The "k-" directions are the long links, due to the third one of the row of H (at position k).
# With k = 1 the third one coincides with the second (H = repetition code, product = surface code): the
# "k-" directions are not added, so at most 4 short links per stabilizer remain.
def _x_directions(k: int) -> Dict[Tuple[float, float], str]:
    """Return the names of the X ancilla -> data directions.

    Args:
        k: La-cross parameter (sets the length of the long links "k-down", "k-left";
           with k = 1 there are none).

    Returns:
        Dictionary shift (dx, dy) -> name of the direction.
    """
    directions = {(0, 0.5): "up", (0, -0.5): "down", (0.5, 0): "right", (-0.5, 0): "left"}
    if k > 1:
        directions.update({(0, -k + 0.5): "k-down", (-k + 0.5, 0): "k-left"})
    return directions


def _z_directions(k: int) -> Dict[Tuple[float, float], str]:
    """Return the names of the Z ancilla -> data directions.

    Args:
        k: La-cross parameter (sets the length of the long links "k-up", "k-right";
           with k = 1 there are none).

    Returns:
        Dictionary shift (dx, dy) -> name of the direction.
    """
    directions = {(0, 0.5): "up", (0, -0.5): "down", (0.5, 0): "right", (-0.5, 0): "left"}
    if k > 1:
        directions.update({(0, k - 0.5): "k-up", (k - 0.5, 0): "k-right"})
    return directions


class Geometry:
    """Geometry of the La-cross code [[n^2 + r^2, k^2, d]] with r = n - k.

    Holds the qubit coordinates, the ancilla -> data links, the code parameters and the logical Z of the chosen
    logical qubit; the attributes are described where they are declared, in __init__.
    It is not created with Geometry() but with Geometry.from_matrix(n, k, q_l), which fills all the attributes.
    """

    def __init__(self):
        """Create an empty geometry: declare the attributes with their type (from_matrix fills them)."""
        # first stim index of the code (0 if it is the first code of the circuit)
        self.first_index: int = 0
        # data qubits: index -> coordinate
        self.data_positions: Dict[int, Tuple[float, float]] = {}
        # ancillas: local index (0 .. n*r-1) -> coordinate
        self.measure_x_positions: Dict[int, Tuple[float, float]] = {}
        self.measure_z_positions: Dict[int, Tuple[float, float]] = {}
        # links: ancilla -> [(data qubit, direction)]
        self.measure_x_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.measure_z_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        # code parameters
        self.n: int = 0
        self.k: int = 0
        self.r: int = 0
        self.h: np.ndarray = np.zeros((0, 0), dtype=int)
        self.distance: int = 0
        # chosen logical qubit (q_l = k*q_1 + q_2) and its logical Z (data qubits)
        self.q_1: int = 0
        self.q_2: int = 0
        self.z_logical: List[int] = []

    @classmethod
    def from_matrix(cls, n: int, k: int, q_l: int, first_index: int = 0, y0: float = 0) -> "Geometry":
        """Build the complete geometry of the La-cross.

        Args:
            n: size of the classical code (5, 6, 8, 11 in the paper).
            k: La-cross parameter (2 in the paper; 1 = unrotated surface code).
            q_l: logical qubit whose logical Z is computed (0 .. k^2-1).
            first_index: stim index of the first data qubit (0 if it is the first code of the circuit).
            y0: vertical shift of all the coordinates (only for the drawing).

        Returns:
            A Geometry object with positions, links, distance and z_logical.

        Raises:
            ValueError: from lacross_distance if (n, k) is not allowed.
            RuntimeError: from _direction if a link has an unexpected shift.
        """
        obj = cls()
        obj.n, obj.k, obj.r = n, k, n - k
        obj.first_index = first_index
        obj.h = matrix_generator(n, k)
        obj.distance = lacross_distance(n, k)
        obj._positions(y0)
        obj._links()
        obj._logical_operator(q_l)
        return obj

    # ---- qubit positions ---------------------------------------------------------------------------------
    def _positions(self, y0: float = 0) -> None:
        """Fill data_positions, measure_x_positions, measure_z_positions with the coordinates (x, y).

        The index of the data follows the order of the columns of Hx/Hz; that of the ancillas the order of the rows.

        Args:
            y0: vertical shift of everything (it does not change the links, which depend only on differences).
        """
        n, r = self.n, self.r
        # main lattice n x n: row i, column j -> (x, y) = (j, n-1-i)
        for i in range(n):
            for j in range(n):
                self.data_positions[i * n + j] = (j, y0 + n - 1 - i)
        # secondary lattice r x r, offset by half a step
        for i in range(r):
            for j in range(r):
                self.data_positions[n * n + i * r + j] = (j + 0.5, y0 + n - 1.5 - i)
        # X ancillas: r rows x n columns, between two rows of the main lattice
        for i in range(r):
            for j in range(n):
                self.measure_x_positions[i * n + j] = (j, y0 + n - 1.5 - i)
        # Z ancillas: n rows x r columns, between two columns of the main lattice
        for i in range(n):
            for j in range(r):
                self.measure_z_positions[i * r + j] = (j + 0.5, y0 + n - 1 - i)

    # ---- ancilla -> data links ---------------------------------------------------------------------------
    def _links(self) -> None:
        """Fill measure_x_links and measure_z_links: ancilla -> [(data qubit, direction), ...].

        The data qubits of an ancilla are the ones of its row of Hx (or Hz), in column order.
        """
        Hx, Hz = hypergraph_product(self.h)
        dir_x, dir_z = _x_directions(self.k), _z_directions(self.k)
        for i in range(self.n * self.r):                 # i = X ancilla number i = row i of Hx (same for Z)
            for j in np.flatnonzero(Hx[i]):              # j = columns with 1 = data qubits of the check
                self.measure_x_links[i].append((int(j), self._direction(j, self.measure_x_positions[i], dir_x, "X", i)))
            for j in np.flatnonzero(Hz[i]):
                self.measure_z_links[i].append((int(j), self._direction(j, self.measure_z_positions[i], dir_z, "Z", i)))

    def _direction(self, j, ancilla_pos, directions, kind, i) -> str:
        """Return the name of the ancilla -> data direction, from the shift between the two coordinates.

        Args:
            j: index of the data qubit.
            ancilla_pos: coordinates (x, y) of the ancilla.
            directions: dictionary from _x_directions or _z_directions.
            kind: "X" or "Z", only for the error message.
            i: index of the ancilla, only for the error message.

        Returns:
            The name of the direction ("up", "k-left", ...).

        Raises:
            RuntimeError: if the shift is not among the expected ones.
        """
        dx = self.data_positions[j][0] - ancilla_pos[0]
        dy = self.data_positions[j][1] - ancilla_pos[1]
        if (dx, dy) not in directions:
            raise RuntimeError(f"ancilla {kind} {i} -> data {j}: unexpected shift ({dx}, {dy})")
        return directions[(dx, dy)]

    # ---- logical operator --------------------------------------------------------------------------------
    def _logical_operator(self, q_l: int) -> None:
        """Fill q_1, q_2 and z_logical for the logical qubit q_l.

        The logical Z is the word q_1 of the kernel of H, placed on column q_2 of the main lattice.

        Args:
            q_l: logical qubit (0 .. k^2-1), q_l = k*q_1 + q_2.
        """
        ker = galois.GF(2)(self.h).null_space()          # basis of the kernel of H over GF(2): k words of length n
        self.q_1, self.q_2 = q_l // self.k, q_l % self.k     # the k^2 logical qubits are the pairs (q_1, q_2)
        self.z_logical = logicalZ_indices(ker[self.q_1], self.q_2)

    # ---- global numbering in stim ------------------------------------------------------------------------
    def index_data_conversion(self, q: int) -> int:
        """Return the stim index of the local data qubit q (0 .. Nd-1): P + q."""
        return self.first_index + q

    def index_measure_x_conversion(self, q: int) -> int:
        """Return the stim index of the local X ancilla q (0 .. NX-1): P + Nd + q."""
        return self.first_index + len(self.data_positions) + q

    def index_measure_z_conversion(self, q: int) -> int:
        """Return the stim index of the local Z ancilla q (0 .. NZ-1): P + Nd + NX + q."""
        return self.first_index + len(self.data_positions) + len(self.measure_x_positions) + q

    def num_qubit(self) -> int:
        """Return the number of qubits of the code, Nd + NX + NZ (first free stim index after it: P + num_qubit())."""
        return len(self.data_positions) + len(self.measure_x_positions) + len(self.measure_z_positions)
