"""Loads the simulation scripts used for the data of the paper, to compare them with the modular protocols.

The paper sources are in the folder paper_sources/ of this repository (PAPER), unmodified. Each data series has a
label (SERIES): MR memory, YR H gate on q_L = 0, XR XY gate (q_L1 = 1, q_L2 = 2, readout X), SF S gate on q_L = 0,
all with the USC gadget, and PCZ, the H gate on q_L = 0 with the Bacon-Shor gadget (folder bacon_shor/). The sources are only imported, never modified. Before importing a source, the md5 of the file and
of its helper module deps.py are checked, so that what is compared is exactly the file that produced the paper data.
"""
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import io
import os
import sys

# folder of the paper sources, in this repository
PAPER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper_sources"))

# label -> (paper source, beginning of the md5, protocol)
SERIES = {
    "MR":  ("memory.py", "837cb595ee52", "memory"),
    "YR":  ("H_qL0.py", "1b07063f4252", "H on q_L=0 (USC)"),
    "XR":  ("XY_q1q2_readX.py", "13b878901a2d", "XY on q1 q2, readout X"),
    "SF":  ("S_qL0.py", "803fd0ec4ca4", "S with S-dagger fold"),
    "PCZ": ("../bacon_shor/H_qL0_bacon_shor.py", "b902bff0fa25", "H with Bacon-Shor"),
}
MD5_DEPS = "add4433421277"                               # beginning of the md5 of deps.py (same in every folder)
DEPS_DIR = "."                                           # deps.py used for sources without one in their folder


def _md5(path):
    """Returns the hexadecimal md5 digest of the file at path."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load(tag):
    """Imports the paper source of a series, after checking its md5 and that of deps.py.

    The folder of deps.py is put first on sys.path (and a previously imported deps is dropped), so that the source
    imports its own helper module; the printout of the source at import time is suppressed.

    Args:
        tag: label of the series, a key of SERIES.

    Returns:
        The imported module (named "paper_<tag>").

    Raises:
        RuntimeError: if the source or deps.py does not have the expected md5.
    """
    rel, expected_md5, _ = SERIES[tag]
    file = os.path.join(PAPER, rel)
    if not _md5(file).startswith(expected_md5):
        raise RuntimeError(f"{tag}: {rel} is not the paper file (different md5)")
    folder = os.path.dirname(file)
    if not os.path.exists(os.path.join(folder, "deps.py")):
        folder = os.path.join(PAPER, DEPS_DIR)
    if not _md5(os.path.join(folder, "deps.py")).startswith(MD5_DEPS):
        raise RuntimeError(f"{tag}: deps.py different from the paper one")
    if folder in sys.path:
        sys.path.remove(folder)
    sys.path.insert(0, folder)
    sys.modules.pop("deps", None)
    loader = importlib.machinery.SourceFileLoader("paper_" + tag, file)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    with contextlib.redirect_stdout(io.StringIO()):
        loader.exec_module(module)
    return module


def task(module, n, p_idx):
    """Returns the exact sinter.Task of the paper for an n and an index of the p grid.

    Args:
        module: paper source loaded with load.
        n: size of the La-cross.
        p_idx: index in the p grid of the paper (sc_ldpc_lib.simulation.P_VALUES).

    Returns:
        The first task yielded by generate_example_tasks of the source (circuit, DEM, metadata).
    """
    with contextlib.redirect_stdout(io.StringIO()):
        return next(module.generate_example_tasks(n, [p_idx]))
