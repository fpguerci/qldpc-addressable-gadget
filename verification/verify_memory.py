"""Checks that the modular memory main (memory/main_memory.py) builds the same experiment as the paper source (MR).

For n = 5, 6, 8 (optionally 11) and p indices 0, 9, 13 of the paper grid, it builds the paper task
(generate_example_tasks of paper_sources/memory.py, loaded read only after the md5 check
in paper_sources.py) and the modular task, and compares their DEMs:
  a) same error mechanisms (same detectors, same observable) with exactly the same probabilities;
  b) same detector coordinates up to the time coordinate: the paper source advances it by 2 per round
     (0, 2, 4, ...), the modular code by 1 (0, 1, 2, ...); so x and y must be equal and t_paper = 2 * t_modular.
     Here the detectors are also compared index by index, since the memory writes them in the same order;
  c) same number of detectors and observables; same metadata (d, rounds).
The DEM is all the decoder sees: if it coincides, the results of the paper hold for the modular main as well.

Usage (from the repository root):
    python verification/verify_memory.py          (n = 5, 6, 8)
    python verification/verify_memory.py 11       (also n = 11, slower)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))                                       # sc_ldpc_lib
sys.path.insert(0, os.path.join(HERE, "..", "memory"))                             # main_memory

import paper_sources as P                  # noqa: E402  (paper sources, read only)
from main_memory import K, memory_ldpc     # noqa: E402
from sc_ldpc_lib.geometry import Geometry      # noqa: E402
from sc_ldpc_lib.simulation import P_VALUES, make_task  # noqa: E402

N_VALUES = [5, 6, 8] + [int(a) for a in sys.argv[1:]]
P_INDICES = [0, 9, 13]


def mechanisms(dem):
    """Maps a DEM to {sorted detector/observable targets: total probability}, merging identical mechanisms."""
    out = {}
    for i in dem.flattened():
        if i.type == "error":
            key = tuple(sorted(str(t) for t in i.targets_copy()))
            out[key] = out.get(key, 0.0) + i.args_copy()[0]
    return out


mr = P.load("MR")
all_ok = True
for n in N_VALUES:
    for idx in P_INDICES:
        paper = P.task(mr, n, idx)
        d = Geometry.from_matrix(n, K, 0).distance
        new = make_task(memory_ldpc(n, K, P_VALUES[idx]), {"p": P_VALUES[idx], "d": d, "rounds": d})
        a, b = paper.detector_error_model, new.detector_error_model
        # a) error mechanisms and probabilities
        ma, mb = mechanisms(a), mechanisms(b)
        same = ma.keys() == mb.keys()
        diff_p = max((abs(ma[x] - mb[x]) for x in ma if x in mb), default=0.0)
        # b) detector coordinates, with the paper time doubled
        ca, cb = a.get_detector_coordinates(), b.get_detector_coordinates()
        coord = ca.keys() == cb.keys() and all(ca[i][:2] == cb[i][:2] and ca[i][2] == 2 * cb[i][2] for i in ca)
        # c) numbers of detectors and observables, metadata
        counts = (a.num_detectors, a.num_observables) == (b.num_detectors, b.num_observables)
        meta = all(paper.json_metadata[x] == new.json_metadata[x] for x in ("d", "rounds"))
        ok = same and diff_p == 0 and coord and counts and meta
        all_ok &= ok
        print(f"[{'OK  ' if ok else 'FAIL'}] n={n:2d} p={P_VALUES[idx]:.2e}: {len(ma)} mechanisms "
              f"(same: {'yes' if same else 'NO'}, max diff p = {diff_p:.1e}), {a.num_detectors} detectors "
              f"(equal coordinates, time x2 in the paper: {'yes' if coord else 'NO'}), "
              f"equal metadata: {'yes' if meta else 'NO'}")
print("\nRESULT:", "the modular main reproduces exactly the DEM of the paper (detector time no longer doubled)"
      if all_ok else "THERE ARE DIFFERENCES")
