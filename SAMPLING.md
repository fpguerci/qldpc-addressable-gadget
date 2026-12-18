# Sampling plan of the paper data

The simulation data are not included in this repository; this file says how many shots were requested to produce the
figure of the paper, so that it can be regenerated with the mains (or with the sources in `paper_sources/` and
`bacon_shor/`).

## Grid

Physical error rates: $p_i = 10^{-4 + 2i/13}$, $i = 0, \dots, 13$ (`numpy.logspace(-4, -2, 14)`, the `--p_indices`
of every script).

La-cross codes ($k = 2$): $n = 6, 8, 11$, i.e. distances $d = 4, 5, 7$. Every run does $d$ rounds.

## Shots per run

One plan for all the protocols (memory, H, XY, S, and the Bacon-Shor H gate). Every run stops at `--max_shots` or at
`max_errors = 1000` logical errors, whichever comes first (`max_errors = 1000` is fixed in all the scripts).

| $d$ ($n$) | $p$ indices | `--max_shots` |
|---|---|---|
| 4 ($n = 6$) | 0 – 6 | 10 000 000 |
| 4 ($n = 6$) | 7 – 13 | 1 000 000 |
| 5 ($n = 8$) | 2 – 3 | 5 000 000 |
| 5 ($n = 8$) | 4 – 6 | 10 000 000 |
| 5 ($n = 8$) | 7 – 13 | 1 000 000 |
| 7 ($n = 11$) | 6 | 10 000 000 |
| 7 ($n = 11$) | 7 | 1 000 000 |
| 7 ($n = 11$) | 8 | 10 000 000 |
| 7 ($n = 11$) | 9 – 10 | 1 000 000 |
| 7 ($n = 11$) | 11 – 13 | 100 000 |

Points not in the table were not simulated. The point $d = 5$, $i = 2$ is not shown in the figure.

Example (H gate, $d = 5$, low-$p$ points):

```bash
python H/main_H.py --n 8 --p_indices 4 5 6 --max_shots 10000000 --file_num 1
```

## How the points of the figure are formed

All the CSV files of one series and one distance are summed point by point (same $p$): total shots and total logical
errors. The logical error rate per round is $p_L^{\text{round}} = 1 - (1 - p_L)^{1/d}$, with $p_L$ = errors / shots,
and the error bar is the binomial standard error propagated to $p_L^{\text{round}}$. This is what
`plot_paper_figure.py` does.

## Exceptions

- **S gate.** Some points were sampled in more than one run, so the figure uses more shots than the table at those
  points. Redoing the S series with the table above (the same shots as the H gate) reproduces the S panel of the
  paper within the statistical error (largest difference $1.1\sigma$).
- **Bacon-Shor gadget, $d = 7$.** Some runs were interrupted before reaching `--max_shots`; at $i = 6$ the figure uses
  $3.7 \times 10^6$ shots in total.

Runs that stop on `max_errors` (high $p$) are not affected by the number of shots.
