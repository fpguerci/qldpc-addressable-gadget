"""Tools shared by the verifications of the gates (verify_H.py, verify_XY.py, verify_S.py).

  - mechanisms / compare_dem: is the DEM of a modular task the same as that of the paper task? A detector is
    identified by its coordinates (x, y, t), not by its index: the two codes write the detectors of a USC round in a
    different order (paper: Z then X; modular: X then Z), which renumbers them without changing the DEM. The time
    coordinate of the paper sources advances by 2 per round, the modular one by 1 (t_paper = 2 * t_modular);
  - forced_copies: makes the paper code use given copies of the logicals (by replacing its functions in memory only,
    the paper file is not touched), so that the closed form of sc_ldpc_lib/usc_gadget.py can be compared with the paper
    method (GF(2) solutions and tableau) also for the optimized order of the copies;
  - signature: links and correlations of a gadget in comparable form, keeping the order of the keys and of the lists
    (the order of the gates and of the detector terms matters for the DEM);
  - check_circuit: deterministic detectors, circuit distance (stim search), two-qubit gates and error mechanisms.
"""
import contextlib
import io

# limits of stim's search for the shortest undetectable logical error (they keep the search tractable; the weight
# found is the shortest among the explored errors)
SEARCH_LIMITS = dict(dont_explore_detection_event_sets_with_size_above=4, dont_explore_edges_with_degree_above=4,
                     dont_explore_edges_increasing_symptom_degree=False, canonicalize_circuit_errors=True)


def mechanisms(dem, t_factor):
    """Maps a DEM to {(set of detector coordinates, set of observables): total probability}.

    Mechanisms with the same symptoms are merged (probabilities added), so the result does not depend on the order
    in which the errors and the detectors are written.

    Args:
        dem: stim.DetectorErrorModel.
        t_factor: the time coordinate of every detector is divided by this factor (2 for the paper, 1 for the
            modular code), so that the coordinates of the two DEMs are directly comparable.

    Returns:
        The dictionary of the error mechanisms.

    Raises:
        RuntimeError: if two detectors have the same coordinates (the identification would be ambiguous).
    """
    coord = {i: (c[0], c[1], c[2] / t_factor) for i, c in dem.get_detector_coordinates().items()}
    if len(set(coord.values())) != len(coord):
        raise RuntimeError("detector coordinates not unique: the comparison by coordinates does not hold")
    out = {}
    for instr in dem.flattened():
        if instr.type == "error":
            det = frozenset(coord[t.val] for t in instr.targets_copy() if t.is_relative_detector_id())
            obs = frozenset(t.val for t in instr.targets_copy() if t.is_logical_observable_id())
            out[(det, obs)] = out.get((det, obs), 0.0) + instr.args_copy()[0]
    return out


def compare_dem(paper, new):
    """Compares the DEM of the paper task with that of the modular task.

    The two are equal when they have the same error mechanisms (same detectors by coordinates, same observables)
    with exactly the same probabilities, the same number of detectors and observables, and the same metadata
    d and rounds. The DEM is all the decoder sees: equal DEMs give the same logical error rates.

    Args:
        paper: sinter.Task of the paper source (detector time doubled).
        new: sinter.Task of the modular main.

    Returns:
        (equal, line of text summarizing the comparison).
    """
    a, b = paper.detector_error_model, new.detector_error_model
    ma, mb = mechanisms(a, 2), mechanisms(b, 1)
    same = ma.keys() == mb.keys()
    diff_p = max((abs(ma[x] - mb[x]) for x in ma if x in mb), default=0.0)
    counts = (a.num_detectors, a.num_observables) == (b.num_detectors, b.num_observables)
    meta = all(paper.json_metadata[x] == new.json_metadata[x] for x in ("d", "rounds"))
    ok = same and diff_p == 0 and counts and meta
    line = (f"{len(ma)} mechanisms (same: {'yes' if same else 'NO'}, max diff p = {diff_p:.1e}), "
            f"{a.num_detectors} detectors (same number: {'yes' if counts else 'NO'}), "
            f"equal metadata: {'yes' if meta else 'NO'}")
    return ok, line


@contextlib.contextmanager
def forced_copies(module, *copies):
    """Context manager that makes the paper module use the given copies of the logicals.

    Inside the block, the successive calls of the paper module to X_disjoint_representations and
    Z_disjoint_representations return the given copies, in the order of the calls; the printout of the module is
    suppressed. On exit the original functions are restored (the paper file is never modified).

    Args:
        module: paper source loaded with paper_sources.load.
        *copies: one list of copies (list of lists of data qubits) per expected call, in the order of the calls.

    Raises:
        RuntimeError: if the paper code asked for fewer copies than given.
    """
    originals = module.X_disjoint_representations, module.Z_disjoint_representations
    queue = [[list(v) for v in c] for c in copies]

    def next_copies(h, op):
        """Replacement of X/Z_disjoint_representations: ignores its arguments and returns the next given copies."""
        return queue.pop(0)

    module.X_disjoint_representations = module.Z_disjoint_representations = next_copies
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
        if queue:
            raise RuntimeError("the paper code asked for fewer copies than expected")
    finally:
        module.X_disjoint_representations, module.Z_disjoint_representations = originals


def signature(obj, fields):
    """Returns the values of some fields of an object in comparable form (plain ints, order preserved).

    Args:
        obj: object holding the fields (a paper Geometry or a modular gate/fold object).
        fields: names of the fields; each is a list of lists or a dictionary {int: list}.

    Returns:
        {field: list of lists of ints, or list of (key, list of ints) pairs in the order of the keys}.
    """
    out = {}
    for c in fields:
        a = getattr(obj, c)
        out[c] = ([[int(x) for x in v] for v in a] if isinstance(a, list)
                  else [(int(k), [int(x) for x in v]) for k, v in a.items()])
    return out


def two_qubit_gates(circuit):
    """Returns the number of two-qubit gates (CX and CZ) of a circuit."""
    return sum(len(i.targets_copy()) // 2 for i in circuit.flattened() if i.name in ("CX", "CZ"))


def check_circuit(circ, d, search_distance, reference=None):
    """Checks that a circuit of the optimized gadget is a valid experiment of distance d.

    The circuit passes if its detectors and observable are deterministic (stim refuses to build the DEM otherwise,
    since no gauge detectors are allowed) and, if search_distance, the stim search finds no undetectable logical
    error with fewer than d faults. With a reference circuit (the "paper" order) the line also reports how many
    two-qubit gates and error mechanisms the optimized gadget saves (information only).

    Args:
        circ: circuit to check.
        d: expected circuit distance.
        search_distance: whether to run the (slow) search for the shortest logical error.
        reference: optional circuit to compare gates and mechanisms with.

    Returns:
        (ok, line of text summarizing the checks).
    """
    try:
        dem = circ.detector_error_model(approximate_disjoint_errors=True)
    except ValueError as e:
        return False, "deterministic NO: " + str(e).splitlines()[0]
    line, ok = "deterministic yes", True
    if search_distance:
        w = len(circ.search_for_undetectable_logical_errors(**SEARCH_LIMITS))
        ok = w >= d
        line += f", shortest logical error found: {w} faults (d = {d})"
    if reference is not None:
        mp = reference.detector_error_model(approximate_disjoint_errors=True).num_errors
        line += (f", 2q gates {two_qubit_gates(reference)} -> {two_qubit_gates(circ)}, "
                 f"mechanisms {mp} -> {dem.num_errors} ({100 * (dem.num_errors / mp - 1):+.1f}%)")
    return ok, line
