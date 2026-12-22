# Estimating the Number of Factors via Denoising

Replication code and data for:

> **Estimating the Number of Factors via Denoising**  
> Qinming Zhang (School of Statistics, University of International Business and Economics)

## Setup

All paths are relative to the repository root. Install Python dependencies (tested on Python 3.13 with CPU PyTorch):

```bash
pip install -r requirements.txt
```

On Windows, set `PYTHONUTF8=1` before running scripts.

## Directory Layout

- `03_code/`: High-dimensional confirmation designs (`d = 100, 200`), spectral competitors, proof verification (`proof_check/`), table/figure builders, and stored summaries.
- `03_code/fix_2026-12-22/`: Sign-aligned rolling out-of-sample PCA pricing evaluation (`emp_i42_oos_aligned.py`), updated Figure 3 (`make_fig3.py`), and standardization/tie-rule checks.
- `first_round/`: Core denoiser library and `d = 50` simulation scripts (`simulation/I4-2/`), empirical portfolio scripts (`empirical/`), and daily excess return datasets (`data/`).

## Reproducing Results

| Step | Script | Seed |
|---|---|---|
| Core denoiser & Jacobian spectrum library | `first_round/simulation/I4-2/i42_lib.py` | — |
| Main `d = 50` simulations (160 + 32 + 30 datasets) | `first_round/simulation/I4-2/i42_full.py`, `i42_strength.py`, `i42_val.py` | `20261220`, `20261221`, `55555` |
| Confirmation panels (`d = 100, 200`) | `03_code/confirm_run.py`, `confirm2_run.py`, `confirm4_run.py` | `2026122018`, `2026122021`, `2026122061` |
| Spectral competitors | `03_code/replicate_spectral.py`, `cf_capped_d50.py`, `emp_spectral.py` | — |
| Empirical 25 and 98 portfolios | `first_round/empirical/emp_i42.py OUT first_round/data` | `777` |
| 40-sample block bootstrap with retraining | `first_round/empirical/emp_i42_boot_fuse.py OUT first_round/data 25port` (or `100port`) | `20261220`, `20261221` |
| Sign-aligned rolling OOS pricing & Figure 3 | `bash run_fix.sh` | — |
| Confirmation table & main figures | `python 03_code/confirm_table.py` and `python 03_code/figure/fig_paper.py first_round` | — |

Set `NO_WAIT=1` when running `confirm4_run.py` to disable host-load throttling.

## License

Code is released under the MIT License. Portfolio return series are sourced from Kenneth French's Data Library (25 and 100 portfolios formed on size and book-to-market, daily value-weighted returns).
