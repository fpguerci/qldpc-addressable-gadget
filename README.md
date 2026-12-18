# Addressable gate-based logical gadget for qLDPC codes

Circuit-level simulation code of

> L. Pecorari, F. P. Guerci, H. Perrin, G. Pupillo,
> *Addressable gate-based logical computation with quantum LDPC codes*,
> [arXiv:2511.06124](https://arxiv.org/abs/2511.06124).

A logical Clifford gate is applied to one chosen logical qubit of a La-cross (hypergraph-product) qLDPC code. The gate
is teleported in through an auxiliary **unrotated surface code (USC)**: transversal CNOT / CZ gates couple the
disjoint representatives of the target logical operator to the auxiliary code, which is then measured. Circuits are
built with [Stim](https://github.com/quantumlib/Stim), sampled with [sinter](https://pypi.org/project/sinter/) and
decoded with BP+OSD from [`ldpc`](https://github.com/quantumgizmos/ldpc).

## Contents

| Folder / file | Content |
|---|---|
| `sc_ldpc_lib/` | Library: GF(2) algebra, La-cross code, geometry, noise, measurement record, code circuits, USC gadget, fold of USC for the S gate, simulation helpers |
| `memory/main_memory.py` | Memory experiment (reference curve of the paper) |
| `H/main_H.py` | H gate on a logical qubit (paper: $q_L = 0$) |
| `XY/main_XY.py` | XY gate on a pair of logical qubits (paper: $q_{L1} = 1$, $q_{L2} = 2$, readout X) |
| `S/main_S.py` | S gate on a logical qubit (paper: $q_L = 0$) |
| `verification/` | Checks of the modular code against the paper sources |
| `paper_sources/` | The unmodified scripts that produced the data of the paper figure (USC gadget) |
| `bacon_shor/` | The unmodified script of the H gate with the Bacon-Shor gadget (panel (d) of the figure) |
| `plot_paper_figure.py` | Redraws the four panels of the paper figure from the CSV files |
| `SAMPLING.md` | Shots and error limits used for the paper data |

Logical qubits are numbered from 0. The data themselves are not included: `SAMPLING.md` says how to regenerate them.

## Installation

```bash
pip install -r requirements.txt
```

## The two circuit orders: `--order paper` and `--order optimized`

The gadget couples row $i$ of the USC to the $i$-th disjoint copy of the logical operator. Which copy goes on which
row is a free choice, and the three gate mains (`H`, `XY`, `S`) offer two:

- **`--order paper` (default).** The order of the copies used for the paper. The circuit is exactly the one that
  produced the paper data: for every protocol in the figure, `verification/` checks that the detector error model
  (DEM) built by the modular main is identical, mechanism by mechanism and probability by probability, to the DEM
  of the corresponding script in `paper_sources/`. Since the DEM is all the decoder sees, this main reproduces the
  paper results.
- **`--order optimized`.** An order chosen to minimize the links of the secondary qubits of the USC (for S, among the
  orders compatible with the fold). The circuit has the same circuit distance $d$ and the same or fewer two-qubit
  gates; the DEM has up to about 5% fewer error mechanisms (for the protocols of the paper at $n = 5, 6, 8$: H
  −2.4% to −3.5%, XY −2.0% to −5.2%, S 0% at $n = 6$ and −1.5% at $n = 8$). **It was not used for the paper**, and its curves do not exactly
  reproduce those of the paper (they are expected to be at the same level or slightly lower).

The memory experiment has no gadget and therefore no `--order` option. Runs with `--order optimized` write to files
with `_optimized` in the name, so the two orders are never mixed.

Two further changes of the modular code with respect to the paper scripts concern speed only and do not change the
circuit: the disjoint copies of the logical operators come from a fast generator (same copies, same order as the paper
helper `deps.py`), and the links and correlations of the transversal gates are written in closed form instead of
being computed with GF(2) solutions and a tableau. Both are checked in `verification/`.

## Running

From the repository root:

```bash
python memory/main_memory.py --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1
python H/main_H.py          --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1 --q_l 0
python XY/main_XY.py        --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1 --q_l1 1 --q_l2 2 --readout X
python S/main_S.py          --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1 --q_l 0
python H/main_H.py          --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1 --order optimized
```

- `--n`: size of the La-cross code ($n = 6, 8, 11$ give $d = 4, 5, 7$).
- `--p_indices`: indices $i = 0, \dots, 13$ of the grid $p_i = 10^{-4 + 2i/13}$.
- `--max_shots`: shots per point; every point also stops at 1000 logical errors.
- `--file_num`: run number, part of the file name. `--num_workers`: sinter workers (default 30).

Each run writes `logs/data_d<d>/<protocol>_..._run<k>.csv` (sinter format, resumed if it already exists) and a
quick plot next to it.

### Paper sources

The scripts in `paper_sources/` and `bacon_shor/` are kept byte-identical to the ones used for the paper (their md5
is checked by `verification/paper_sources.py`); comments in them are partly in Italian. They take the same
arguments as the mains (without `--order`, `--q_l`) and all write `logs/data_d<d>/d<d>_pidx..._run<k>.csv`, so run
each one from its own folder. They do not create the `logs/data_d<d>` folders: create them first.

```bash
mkdir -p runs/H/logs/data_d4 && cd runs/H && python ../../paper_sources/H_qL0.py --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1
cd bacon_shor && mkdir -p logs/data_d4 && python H_qL0_bacon_shor.py --n 6 --p_indices 9 10 --max_shots 1000000 --file_num 1
```

| Script | Protocol | Decoder `ms_scaling_factor` |
|---|---|---|
| `paper_sources/memory.py` | memory, logical Z of $q_L = 0$ | 0.3 |
| `paper_sources/H_qL0.py` | H gate on $q_L = 0$, USC gadget | 0.2 |
| `paper_sources/XY_q1q2_readX.py` | XY gate on $q_{L1} = 1$, $q_{L2} = 2$, readout X, USC gadget | 0.2 |
| `paper_sources/S_qL0.py` | S gate on $q_L = 0$, USC gadget | 0.2 |
| `bacon_shor/H_qL0_bacon_shor.py` | H gate on $q_L = 0$, Bacon-Shor gadget | 0.2 |

`paper_sources/deps.py` and `bacon_shor/deps.py` are the same helper module (La-cross algebra and disjoint
representations of the logical operators).

The Bacon-Shor gadget is the near-term variant discussed in the paper; it has only a pseudo-threshold. The
scalable, fault-tolerant gadget is the USC one.

## Reproducing the figure

1. Generate the data following `SAMPLING.md` (memory, H on $q_L = 0$, XY on $(1, 2)$ with readout X, S on
   $q_L = 0$ with the mains and the default `--order paper`; the Bacon-Shor H gate from `bacon_shor/`).
2. Run `python plot_paper_figure.py`. It sums all the CSV files of each series per point and writes
   `paper_figure.pdf` and `paper_figure.png`. The glob pattern of each series can be changed with `--H`, `--XY`,
   `--S`, `--memory`, `--BS` (e.g. to plot data produced with the paper sources).

Panels: (a) H gate, (b) XY gate, (c) S gate, each with the memory as reference; (d) H gate with the surface-code
gadget against the Bacon-Shor gadget. The vertical axis is the logical error rate per round,
$p_L^{\text{round}} = 1 - (1 - p_L)^{1/d}$.

## Verification

```bash
python verification/verify_memory.py
python verification/verify_H.py
python verification/verify_XY.py
python verification/verify_S.py
```

Each script prints one line per check and a final verdict; add `11` as argument to include $n = 11$ (slower). They
check that:

1. with `--order paper` the DEM is identical to that of the paper source, for $n = 5, 6, 8$ and $p$ indices 0, 9, 13;
2. with `--order optimized` the links and correlations computed in closed form coincide with those that the paper
   code computes with its own method for the same copies; every detector and the observable are deterministic; the
   circuit distance is $d$ (stim search for undetectable logical errors, $n \le 8$); the scripts also print the
   gates and error mechanisms saved.

## Noise model and decoder

One-parameter circuit-level Pauli noise $p$ (`sc_ldpc_lib/noise.py`): two-qubit depolarizing noise after every CNOT
and CZ, a flip error after every reset and before every measurement. Single-qubit gates and idling are noiseless.
Atom loss, transport and Rydberg-specific noise are not included.

Decoder: `SinterBpOsdDecoder(max_iter=4, bp_method="ms", schedule="parallel", osd_method="osd_cs", osd_order=1)` with
`ms_scaling_factor` 0.3 for the memory and 0.2 for the gates.

## Citation

If you use this code, please cite the paper above (see `CITATION.cff`).

## License and patent notice

This software is released under the
[PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0)
(`LICENSE.md`). Academic research, teaching and other noncommercial use are allowed.
Commercial use is **not** allowed.

The protocol is the subject of a patent. The license grants patent rights only for
noncommercial purposes. For commercial licensing, contact the authors. See `NOTICE`.
