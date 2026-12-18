"""Checks the modular XY gate main (XY/main_XY.py) against the paper source of the series XR (read only).

The series of the paper figure: XR (q_l1 = 1, q_l2 = 2, readout X).
The main uses the optimized gadget of sc_ldpc_lib/usc_gadget.py; the steps are the same as in verify_H.py:

  1. order "paper": the DEM of the modular main is identical to the DEM of the paper task (generate_example_tasks of
     the source) for the three series and p indices 0, 9, 13 (same error mechanisms with the same probabilities,
     same number of detectors, same metadata): the main reproduces the paper results;
  2. order "optimized":
     a) the links and correlations of the three transversal gates (CNOT on q_l2, CNOT on q_l1, CZ on q_l1) are
        identical, also in their order, to those that the paper code computes with its GF(2) and tableau method
        when it is forced to use the same copies in the same order;
     b) the detectors and the observable are deterministic;
     c) circuit distance = d (stim search; only for n <= 8);
     d) number of two-qubit gates and of error mechanisms saved with respect to the paper (information only).
The disjoint representations (fast generator against deps.py) are checked once, in verify_H.py.
The comparison tools are in comparison.py.

Usage (from the repository root):
    python verification/verify_XY.py          (n = 5, 6, 8)
    python verification/verify_XY.py 11       (also n = 11, slower)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))                                       # sc_ldpc_lib
sys.path.insert(0, os.path.join(HERE, "..", "XY"))                                 # main_XY

import paper_sources as P                  # noqa: E402  (paper sources, read only)
from comparison import check_circuit, compare_dem, forced_copies, signature   # noqa: E402
from main_XY import K, multiqubit_rotation_protocol as protocol                # noqa: E402
from sc_ldpc_lib.geometry import Geometry      # noqa: E402
from sc_ldpc_lib.simulation import P_VALUES, make_task  # noqa: E402
from sc_ldpc_lib.usc_gadget import build_cnot, build_cz, logical_copies, order_copies  # noqa: E402

N_VALUES = [5, 6, 8] + [int(a) for a in sys.argv[1:]]
P_INDICES = [0, 9, 13]
SERIES = [("XR", 1, 2, "X")]   # (label, q_l1, q_l2, readout)
# field of the paper Geometry -> (modular gate, its field): the paper keeps the three gates in one object, with the
# suffix _2 for the CNOT on q_l2 and _1 for the gates on q_l1
FIELDS = {"cnot_data_usc_to_ldpc_2": ("cnot2", "cnot_data_usc_to_ldpc"),
          "cnot_measure_x_usc_to_x_ldpc_2": ("cnot2", "cnot_measure_x_usc_to_x_ldpc"),
          "cnot_z_measure_ldpc_to_usc_2": ("cnot2", "cnot_z_measure_ldpc_to_usc"),
          "cnot_data_usc_to_ldpc_1": ("cnot1", "cnot_data_usc_to_ldpc"),
          "cnot_measure_x_usc_to_x_ldpc_1": ("cnot1", "cnot_measure_x_usc_to_x_ldpc"),
          "cnot_z_measure_ldpc_to_usc_1": ("cnot1", "cnot_z_measure_ldpc_to_usc"),
          "cz_data_usc_to_ldpc_1": ("cz1", "cz_data_usc_to_ldpc"),
          "cz_measure_x_usc_to_z_ldpc_1": ("cz1", "cz_measure_x_usc_to_z_ldpc"),
          "cz_measure_x_ldpc_to_z_usc_1": ("cz1", "cz_measure_x_ldpc_to_z_usc")}


def verdict(ok):
    """Returns the tag printed in front of a check: "OK  " or "FAIL"."""
    return "OK  " if ok else "FAIL"


all_ok = True
sources = {tag: P.load(tag) for tag, *_ in SERIES}

# 1. order "paper": DEM identical to the three series
print("1. order 'paper': DEM identical to the paper")
for tag, q1, q2, readout in SERIES:
    for n in N_VALUES:
        d = Geometry.from_matrix(n, K, q1).distance
        for idx in P_INDICES:
            new = make_task(protocol(n, K, P_VALUES[idx], q1, q2, readout, "paper"),
                            {"p": P_VALUES[idx], "d": d, "rounds": d})
            ok, line = compare_dem(P.task(sources[tag], n, idx), new)
            all_ok &= ok
            print(f"   [{verdict(ok)}] {tag} n={n:2d} p={P_VALUES[idx]:.2e}: {line}")

# 2a. order "optimized": closed form == paper method with the copies in the same order
#     (the linking of the gates does not depend on the readout)
print("\n2a. order 'optimized': links and correlations equal to those of the paper code, same order of the copies")
for tag, q1, q2, _ in SERIES[:2]:
    for n in N_VALUES:
        ldpc = Geometry.from_matrix(n, K, q1)
        x1, z1 = order_copies(ldpc.h, *logical_copies(ldpc, q1))
        x2, z2 = logical_copies(ldpc, q2)
        x2, _ = order_copies(ldpc.h, x2)
        gate = {"cnot2": build_cnot(ldpc, x2), "cnot1": build_cnot(ldpc, x1), "cz1": build_cz(ldpc, z1)}
        ours = {c: signature(gate[g], [field])[field] for c, (g, field) in FIELDS.items()}
        with forced_copies(sources[tag], x1, z1, x2, z2):     # the paper asks for X1, Z1, X2, Z2 in this order
            paper_geometry = sources[tag].Geometry.from_matrix(n, K, q1, q2)
        ok = signature(paper_geometry, list(FIELDS)) == ours
        all_ok &= ok
        print(f"   [{verdict(ok)}] q_l=({q1},{q2}) n={n:2d}")

# 2b-d. order "optimized": valid circuit, distance, savings
print("\n2b-d. order 'optimized': deterministic detectors, circuit distance, gates and mechanisms with respect to the "
      "paper")
for tag, q1, q2, readout in SERIES:
    for n in N_VALUES:
        d = Geometry.from_matrix(n, K, q1).distance
        ok, line = check_circuit(protocol(n, K, 1e-3, q1, q2, readout, "optimized"), d, n <= 8,
                                 protocol(n, K, 1e-3, q1, q2, readout, "paper"))
        all_ok &= ok
        print(f"   [{verdict(ok)}] {tag} n={n:2d}: {line}")

print("\nRESULT:", "everything verified: the modular main redoes the paper (order 'paper') and the optimized gadget "
      "is correct (order 'optimized')" if all_ok else "THERE ARE DIFFERENCES")
