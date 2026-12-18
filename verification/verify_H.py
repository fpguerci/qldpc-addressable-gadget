"""Checks the modular H gate main (H/main_H.py) against the paper source of the series YR (read only).

The main uses the optimized gadget of sc_ldpc_lib/usc_gadget.py, which differs from the paper in two ways: the order of
the copies of the logicals on the rows of USC (hence a different circuit), and links and correlations written in
closed form instead of being computed with GF(2) solutions and a tableau. The steps below prove that (i) with
order="paper" the main is exactly the paper experiment and (ii) the optimized gadget is a correct one:

  0. disjoint representations: the fast generator of sc_ldpc_lib/lacross.py returns the same copies, in the same order,
     as the functions of the paper helper deps.py, for every n and every logical qubit;
  1. order "paper": the DEM of the modular main is identical to the DEM of the paper task (generate_example_tasks of
     the source) for q_l = 0 (YR) and p indices 0, 9, 13: same error mechanisms with the same
     probabilities, same number of detectors, same metadata. Since the DEM is all the decoder sees, the closed form
     and the rest of the main reproduce the paper results;
  2. order "optimized":
     a) the links and correlations of the closed form are identical (also in their order) to those that the paper
        code computes with its GF(2) and tableau method when it is forced to use the same copies in the same order:
        the closed form is not tied to the paper order;
     b) the detectors and the observable are deterministic, for q_l = 0..3;
     c) circuit distance = d: the stim search finds no undetectable logical error with fewer than d faults
        (only for n <= 8, at n = 11 it is too slow);
     d) number of two-qubit gates and of error mechanisms saved with respect to the paper (information only).
The comparison tools are in comparison.py.

Usage (from the repository root):
    python verification/verify_H.py          (n = 5, 6, 8)
    python verification/verify_H.py 11       (also n = 11, slower)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))                                       # sc_ldpc_lib
sys.path.insert(0, os.path.join(HERE, "..", "H"))                                  # main_H

import galois                              # noqa: E402
import paper_sources as P                  # noqa: E402  (paper sources, read only)
from comparison import check_circuit, compare_dem, forced_copies, signature   # noqa: E402
from main_H import K, rotation_protocol    # noqa: E402
from sc_ldpc_lib import lacross as L           # noqa: E402
from sc_ldpc_lib.geometry import Geometry      # noqa: E402
from sc_ldpc_lib.simulation import P_VALUES, make_task  # noqa: E402
from sc_ldpc_lib.usc_gadget import build_cnot, build_cz, logical_copies, order_copies  # noqa: E402

N_VALUES = [5, 6, 8] + [int(a) for a in sys.argv[1:]]
P_INDICES = [0, 9, 13]
# fields holding the links and correlations of a transversal CNOT / CZ (same names in the paper Geometry)
FIELDS_CNOT = ["cnot_data_usc_to_ldpc", "cnot_measure_x_usc_to_x_ldpc", "cnot_z_measure_ldpc_to_usc"]
FIELDS_CZ = ["cz_data_usc_to_ldpc", "cz_measure_x_usc_to_z_ldpc", "cz_measure_x_ldpc_to_z_usc"]


def verdict(ok):
    """Returns the tag printed in front of a check: "OK  " or "FAIL"."""
    return "OK  " if ok else "FAIL"


all_ok = True

# 0. disjoint representations: lacross.py against deps.py
print("0. disjoint representations (fast generator) equal to deps.py")
deps = P.load("YR")  # the YR source imports the functions of deps.py: they are called through its namespace
for n in N_VALUES:
    h = L.matrix_generator(n, K)
    ker = galois.GF(2)(h).null_space()
    equal = True
    for q_l in range(K * K):
        q1, q2 = q_l // K, q_l % K              # logical qubit q_l = K * q1 + q2
        a =deps.X_disjoint_representations(galois.GF(2)(h), deps.logicalX_indices(ker[q2], q1))
        c = deps.Z_disjoint_representations(galois.GF(2)(h), deps.logicalZ_indices(ker[q1], q2))
        equal &= [[int(x) for x in v] for v in a] == L.X_disjoint_representations(h, L.logicalX_indices(ker[q2], q1))
        equal &= [[int(x) for x in v] for v in c] == L.Z_disjoint_representations(h, L.logicalZ_indices(ker[q1], q2))
    all_ok &= equal
    print(f"   [{verdict(equal)}] n={n:2d}, q_l = 0..3")

# 1. order "paper": DEM identical to YR (q_l = 0)
print("\n1. order 'paper': DEM identical to the paper")
sources = {}
for tag, q_l in (("YR", 0),):
    sources[q_l] = P.load(tag)
    for n in N_VALUES:
        d = Geometry.from_matrix(n, K, q_l).distance
        for idx in P_INDICES:
            new = make_task(rotation_protocol(n, K, P_VALUES[idx], q_l, "paper"),
                            {"p": P_VALUES[idx], "d": d, "rounds": d})
            ok, line = compare_dem(P.task(sources[q_l], n, idx), new)
            all_ok &= ok
            print(f"   [{verdict(ok)}] {tag} n={n:2d} p={P_VALUES[idx]:.2e}: {line}")

# 2a. order "optimized": closed form == paper method with the copies in the same order
print("\n2a. order 'optimized': links and correlations equal to those of the paper code, same order of the copies")
for q_l, module in sources.items():
    for n in N_VALUES:
        ldpc = Geometry.from_matrix(n, K, q_l)
        x, z = order_copies(ldpc.h, *logical_copies(ldpc, q_l))
        ours = {**signature(build_cnot(ldpc, x), FIELDS_CNOT), **signature(build_cz(ldpc, z), FIELDS_CZ)}
        with forced_copies(module, x, z):           # the paper asks first for the X copies, then for the Z ones
            paper_geometry = module.Geometry.from_matrix(n, K, q_l)
        ok = signature(paper_geometry, FIELDS_CNOT + FIELDS_CZ) == ours
        all_ok &= ok
        print(f"   [{verdict(ok)}] q_l={q_l} n={n:2d}")

# 2b-d. order "optimized": valid circuit, distance, savings
print("\n2b-d. order 'optimized': deterministic detectors, circuit distance, gates and mechanisms with respect to the "
      "paper")
for n in N_VALUES:
    for q_l in range(K * K):
        d = Geometry.from_matrix(n, K, q_l).distance
        reference = rotation_protocol(n, K, 1e-3, q_l, "paper") if q_l in sources else None
        ok, line = check_circuit(rotation_protocol(n, K, 1e-3, q_l, "optimized"), d, n <= 8, reference)
        all_ok &= ok
        print(f"   [{verdict(ok)}] q_l={q_l} n={n:2d}: {line}")

print("\nRESULT:", "everything verified: the modular main redoes the paper (order 'paper') and the optimized gadget "
      "is correct (order 'optimized')" if all_ok else "THERE ARE DIFFERENCES")
