"""Layer 5 - simulation: command-line arguments, sinter tasks, decoder, data collection, plot.

Only the pieces common to all protocols are here; every main chooses the protocol, the decoder parameter and the
file names.
The DEM is built without allow_gauge_detectors: if a detector were random, stim raises an error instead of
silently accepting it (protocols with intended random detectors pass gauge=True).

Typical flow in a main:
    args  = parse_args(...)                               # what to simulate
    tasks = grid_tasks(circuit_of_p, ...)                 # a circuit + DEM for every p
    stats = collect(tasks, args, bposd(...), csv)         # samples, decodes, saves the CSV
    plot(stats, title, png)                               # logical error vs p
"""
import argparse
import json
import os
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import sinter
import stim
from ldpc.sinter_decoders.sinter_bposd_decoder import SinterBpOsdDecoder
from matplotlib import pyplot as plt

# command-line option --order of the gate mains (H, XY, S): which order of the copies of the logicals the USC gadget uses
ORDER_OPTION = dict(choices=["paper", "optimized"], default="paper",
                    help="paper (default): exactly the circuit used for the data of the paper; optimized: optimized "
                         "order of the copies (same circuit distance, same or fewer gates; not used for the paper)")

P_VALUES = np.logspace(-4, -2, 14)       # grid of physical error rates p: 14 points from 1e-4 to 1e-2, indices 0..13


def parse_args(description: str = "", extra: Optional[Dict[str, dict]] = None) -> argparse.Namespace:
    """Read the command-line arguments common to all the mains.

    Args:
        description: text shown by --help.
        extra: arguments specific to a protocol, name -> argparse options
               (e.g. {"--q_l": dict(type=int, default=0, help="logical qubit")}).

    Returns:
        Namespace with max_shots, n, p_indices, file_num, num_workers (and the extra ones).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--max_shots", type=int, required=True)          # maximum shots for every p
    parser.add_argument("--n", type=int, required=True)                  # size of the La-cross (5, 6, 8, 11)
    parser.add_argument("--p_indices", type=int, nargs="+", required=True,
                        help="indices of the points of P_VALUES to use (0-13)")
    parser.add_argument("--file_num", type=int, required=True)           # run number, ends up in the file name
    parser.add_argument("--num_workers", type=int, default=30, help="number of sinter workers (default 30)")
    for name, options in (extra or {}).items():
        parser.add_argument(name, **options)
    return parser.parse_args()


def chosen_p(p_indices: List[int]) -> List[float]:
    """Convert grid indices into values of p.

    Args:
        p_indices: indices in P_VALUES (0 .. 13).

    Returns:
        List of the corresponding p, in the same order.

    Raises:
        ValueError: if an index is outside the grid.
    """
    for i in p_indices:
        if not 0 <= i < len(P_VALUES):
            raise ValueError(f"Index {i} out of range (0-{len(P_VALUES) - 1})")
    return [P_VALUES[i] for i in p_indices]


def make_task(circuit: stim.Circuit, metadata: Dict, gauge: bool = False,
              options: Optional[sinter.CollectionOptions] = None) -> sinter.Task:
    """Build the sinter task of a circuit: circuit + DEM + metadata.

    Args:
        circuit: complete circuit with detectors and observable.
        metadata: dictionary saved in the CSV together with the results (p, d, rounds, ...).
        gauge: True only for protocols with intended random detectors.
        options: limits of this task only (e.g. its own max_shots); sinter takes the minimum with the global ones.

    Returns:
        sinter.Task.

    Raises:
        stim's error from detector_error_model if a detector is random and gauge is False.
    """
    # approximate_disjoint_errors=True: stim approximates noise channels with disjoint cases as independent errors.
    dem = circuit.detector_error_model(approximate_disjoint_errors=True, allow_gauge_detectors=gauge)
    if options is None:                      # sinter.Task needs an object, not None (no limits of its own)
        options = sinter.CollectionOptions()
    return sinter.Task(circuit=circuit, detector_error_model=dem, json_metadata=metadata, collection_options=options)


def same_p(a: float, b: float) -> bool:
    """True if two values of p are the same grid point (they may differ in the last bits, see existing_variants)."""
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def existing_variants(p: float, metadata: Dict, resume_csv: Optional[str]) -> List[Tuple[float, int]]:
    """Return the values of p already used in resume_csv for the same point, with their shots (most shots first).

    np.logspace can give a p that differs in the last bit on different machines (e.g. 0.0001 and
    9.999999999999999e-05 on two nodes of the cluster). sinter recognises a task by its circuit and metadata, so a
    different last bit is a new task: a job resumed on another node would restart that point from zero. grid_tasks
    reuses the value with the most shots, which makes the resume exact.
    """
    if not resume_csv or not os.path.exists(resume_csv):
        return []
    found: Dict[float, int] = {}
    for stat in sinter.read_stats_from_csv_files(resume_csv):
        meta = stat.json_metadata
        if not isinstance(meta, dict) or "p" not in meta or not same_p(meta["p"], p):
            continue
        if {k: v for k, v in meta.items() if k != "p"} == metadata:
            found[meta["p"]] = found.get(meta["p"], 0) + stat.shots
    return sorted(found.items(), key=lambda item: -item[1])


def shot_targets(csv: Optional[str]) -> Optional[Dict[int, int]]:
    """Shots wanted for every p index, from the file <csv without .csv>.target.json, if it exists.

    The file is {"shots_per_p": {"<p index>": shots, ...}}. With it, every p stops exactly at its number of shots
    (counting all the variants of p already in the CSV) and the limit on the logical errors is not used: it is how
    the campaign repeats the shots of the paper point by point.
    """
    if not csv:
        return None
    path = (csv[:-len(".csv")] if csv.endswith(".csv") else csv) + ".target.json"
    if not os.path.exists(path):
        return None
    return {int(i): int(s) for i, s in json.load(open(path))["shots_per_p"].items()}


def grid_tasks(build: Callable[[float], stim.Circuit], p_indices: List[int],
               metadata: Dict, gauge: bool = False, resume_csv: Optional[str] = None) -> Iterator[sinter.Task]:
    """Yield one task for every chosen p.

    The circuits are built lazily, one at a time, when sinter asks for them.

    Args:
        build: function p -> circuit of the protocol (e.g. lambda p: memory_ldpc(n, 2, p)).
        p_indices: indices of the p in P_VALUES.
        metadata: metadata common to all the tasks (e.g. d, rounds); "p" is added to each one.
        gauge: passed to make_task.
        resume_csv: the CSV that collect will resume (same path). A p already present in it is reused exactly
            (see existing_variants); if a .target.json is next to it, each p gets its own max_shots (see
            shot_targets) and a p that already has them is skipped.

    Yields:
        sinter.Task, one per p still to be sampled.

    Raises:
        ValueError: if a target file exists but does not list one of the p indices.
    """
    targets = shot_targets(resume_csv)
    for i, p in zip(p_indices, chosen_p(p_indices)):
        variants = existing_variants(p, metadata, resume_csv)
        if variants:
            p = variants[0][0]
        options = None
        if targets is not None:
            if i not in targets:
                raise ValueError(f"{resume_csv}: the target file has no shots for p index {i}")
            remaining = targets[i] - sum(shots for _, shots in variants[1:])   # sinter counts variants[0] itself
            if remaining <= (variants[0][1] if variants else 0):
                print(f"p index {i}: the {targets[i]:,} target shots are already collected")
                continue
            options = sinter.CollectionOptions(max_shots=remaining)
        yield make_task(build(p), {"p": p, **metadata}, gauge, options)


def merge_same_point(samples: List[sinter.TaskStats]) -> List[sinter.TaskStats]:
    """Sum the statistics of the same grid point saved under p values that differ only in the last bits.

    (CSVs written before resumed_p existed can contain such pairs; they are the same physical point.)
    """
    merged: List[sinter.TaskStats] = []
    for stat in samples:
        meta = stat.json_metadata
        for i, old in enumerate(merged):
            om = old.json_metadata
            if (om.get("d") == meta.get("d") and om.get("rounds") == meta.get("rounds")
                    and same_p(om["p"], meta["p"]) and old.decoder == stat.decoder):
                merged[i] = sinter.TaskStats(strong_id=old.strong_id, decoder=old.decoder, json_metadata=om,
                                             shots=old.shots + stat.shots, errors=old.errors + stat.errors,
                                             discards=old.discards + stat.discards,
                                             seconds=old.seconds + stat.seconds)
                break
        else:
            merged.append(stat)
    return merged


def bposd(ms_scaling_factor: float) -> SinterBpOsdDecoder:
    """Return the BP+OSD decoder used for all protocols (min-sum BP, 4 iterations, OSD-CS of order 1).

    Args:
        ms_scaling_factor: min-sum scaling factor, the only parameter that changes between the protocols
            (0.3 for the memory, 0.2 for the gates).

    Returns:
        SinterBpOsdDecoder to pass to collect.
    """
    return SinterBpOsdDecoder(max_iter=4,                       # belief propagation iterations
                              bp_method="ms",                   # min-sum
                              ms_scaling_factor=ms_scaling_factor,
                              schedule="parallel",
                              osd_method="osd_cs", osd_order=1)  # OSD combination-sweep of order 1


def collect(tasks: Iterator[sinter.Task], args: argparse.Namespace, decoder: SinterBpOsdDecoder,
            csv: str, max_errors: int = 1000) -> List[sinter.TaskStats]:
    """Sample and decode all the tasks with sinter.collect.

    For every task it samples shots until it reaches max_shots or max_errors logical errors; with a target file next
    to `csv` (see shot_targets) every task stops at its own number of shots instead.
    If `csv` already exists, it resumes from where it stopped.

    Args:
        tasks: the tasks (from grid_tasks).
        args: command-line arguments (uses num_workers and max_shots).
        decoder: the decoder (from bposd).
        csv: results file; its folder is created if missing.
        max_errors: number of logical errors after which a task stops.

    Returns:
        List of sinter.TaskStats, one per task (shots, errors, metadata).
    """
    os.makedirs(os.path.dirname(csv) or ".", exist_ok=True)
    max_shots = args.max_shots
    if shot_targets(csv) is not None:          # every task has its own max_shots (grid_tasks): no global limits
        max_shots, max_errors = None, None
    return sinter.collect(num_workers=args.num_workers, max_shots=max_shots, max_errors=max_errors,
                          tasks=tasks, decoders=["bposd"], custom_decoders={"bposd": decoder},
                          print_progress=True, save_resume_filepath=csv)


def plot(samples: List[sinter.TaskStats], title: str, png: str) -> None:
    """Save the plot of the logical error rate per round as a function of p, one curve per distance.

    Args:
        samples: results of collect (the metadata p, d, rounds are needed).
        title: title of the plot.
        png: file in which to save it.
    """
    fig, axis = plt.subplots(1, 1)
    sinter.plot_error_rate(ax=axis, stats=merge_same_point(samples),     # one point per p (see merge_same_point)
                           group_func=lambda stat: f"d={stat.json_metadata['d']}",        # one curve per d
                           x_func=lambda stat: stat.json_metadata["p"],                    # x axis: p
                           failure_units_per_shot_func=lambda stat: stat.json_metadata["rounds"],  # error per round
                           line_fits=("log", "log"))
    axis.set_ylim(1e-7, 5e+0)
    axis.set_xlim(1e-4, 1e-2)
    axis.set_ylabel("Logical Error Rate")
    axis.set_xlabel("Physical Error Rate")
    axis.set_title(title)
    axis.loglog()
    axis.grid(which="major")
    axis.grid(which="minor")
    axis.legend()
    fig.savefig(png, dpi=100)
    plt.close(fig)
