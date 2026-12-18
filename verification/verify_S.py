"""Checks the modular S gate main (S/main_S.py) against the paper source of the series SF (read only).

The main uses the optimized gadget of sc_ldpc_lib/usc_gadget.py and the direct rule of sc_ldpc_lib/s_fold.py for the
correlation of the fold of USC; the steps are the same as in verify_H.py:

  1. order "paper": the DEM of the modular main is identical to the DEM of the paper task (generate_example_tasks of
     the source) for p indices 0, 9, 13 (same error mechanisms with the same probabilities, same number of
     detectors, same metadata): the closed form of the CZ, the rule of the fold and the rest of the main reproduce
     the paper results;
  2. order "optimized":
     a) links and correlations of the CZ, pairs and correlations of the fold of USC and the copy of the logical X
        read at the end are identical, also in their order, to those that the paper code computes with its GF(2)
        and tableau method when it is forced to use the same copies in the same order;
     b) the detectors and the observable are deterministic;
     c) circuit distance = d (stim search; only for n <= 8);
     d) number of two-qubit gates and of error mechanisms saved with respect to the paper (information only).
The S gate works for n = 6, 8, 11 (for n = 5 no copy of the logical X is compatible with the fold).
The disjoint representations (fast generator against deps.py) are checked once, in verify_H.py.
The comparison tools are in comparison.py.

Usage (from the repository root):
    python verification/verify_S.py          (n = 6, 8)
    python verification/verify_S.py 11       (also n = 11, slower)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))                                       # sc_ldpc_lib
sys.path.insert(0, os.path.join(HERE, "..", "S"))                                  # main_S

import paper_sources as P                  # noqa: E402  (paper sources, read only)
from comparison import check_circuit, compare_dem, forced_copies, signature   # noqa: E402
from main_S import K, rotation_protocol    # noqa: E402
from sc_ldpc_lib.geometry import Geometry      # noqa: E402
from sc_ldpc_lib.s_fold import build_usc_fold, fold_x_index                       # noqa: E402
from sc_ldpc_lib.simulation import P_VALUES, make_task  # noqa: E402
from sc_ldpc_lib.usc_gadget import build_cz, logical_copies, order_copies, usc_geometry  # noqa: E402

N_VALUES = [6, 8] + [int(a) for a in sys.argv[1:]]
P_INDICES = [0, 9, 13]
Q_L = 0                                     # the paper uses q_l = 0
# fields holding the links and correlations of the CZ and of the fold of USC (same names in the paper Geometry)
FIELDS_CZ = ["cz_data_usc_to_ldpc", "cz_measure_x_usc_to_z_ldpc", "cz_measure_x_ldpc_to_z_usc"]
FIELDS_FOLD = ["S_gate_control_target_pairs", "S_gate_ancilla_pairs", "s_gate_measure_x_to_z"]


def verdict(ok):
    """Returns the tag printed in front of a check: "OK  " or "FAIL"."""
    return "OK  " if ok else "FAIL"


all_ok = True
source = P.load("SF")

# 1. order "paper": DEM identical to SF
print("1. order 'paper': DEM identical to the paper")
for n in N_VALUES:
    d = Geometry.from_matrix(n, K, Q_L).distance
    for idx in P_INDICES:
        new = make_task(rotation_protocol(n, K, P_VALUES[idx], Q_L, "paper"),
                        {"p": P_VALUES[idx], "d": d, "rounds": d})
        ok, line = compare_dem(P.task(source, n, idx), new)
        all_ok &= ok
        print(f"   [{verdict(ok)}] SF n={n:2d} p={P_VALUES[idx]:.2e}: {line}")

# 2a. order "optimized": closed form and fold rule == paper method with the copies in the same order
print("\n2a. order 'optimized': CZ, fold of USC and copy read equal to those of the paper code, same order of the "
      "copies")
for n in N_VALUES:
    ldpc = Geometry.from_matrix(n, K, Q_L)
    d = ldpc.distance
    x, z = order_copies(ldpc.h, *logical_copies(ldpc, Q_L),
                        constraint=lambda pos: any(pos[r] == d - 1 - r for r in range(d)))
    cz = build_cz(ldpc, z)
    fold = build_usc_fold(usc_geometry(ldpc, y0=n + 1), y0=n + 1)
    with forced_copies(source, x, z):              # the paper asks first for the X copies, then for the Z ones
        paper_geometry = source.Geometry.from_matrix(n, K, Q_L)
    equal_cz = signature(paper_geometry, FIELDS_CZ) == signature(cz, FIELDS_CZ)
    equal_fold = (signature(paper_geometry, FIELDS_FOLD) == signature(fold, FIELDS_FOLD)
                  and list(paper_geometry.S_gate_single) == fold.S_gate_single)
    equal_x = source.indice_x_fold(paper_geometry) == fold_x_index(ldpc, x, cz)
    ok = equal_cz and equal_fold and equal_x
    all_ok &= ok
    print(f"   [{verdict(ok)}] n={n:2d}: CZ {'yes' if equal_cz else 'NO'}, fold {'yes' if equal_fold else 'NO'}, "
          f"copy read {'yes' if equal_x else 'NO'}")

# 2b-d. order "optimized": valid circuit, distance, savings
print("\n2b-d. order 'optimized': deterministic detectors, circuit distance, gates and mechanisms with respect to the "
      "paper")
for n in N_VALUES:
    d = Geometry.from_matrix(n, K, Q_L).distance
    ok, line = check_circuit(rotation_protocol(n, K, 1e-3, Q_L, "optimized"), d, n <= 8,
                             rotation_protocol(n, K, 1e-3, Q_L, "paper"))
    all_ok &= ok
    print(f"   [{verdict(ok)}] SF n={n:2d}: {line}")

print("\nRESULT:", "everything verified: the modular main redoes the paper (order 'paper') and the optimized gadget "
      "is correct (order 'optimized')" if all_ok else "THERE ARE DIFFERENCES")
