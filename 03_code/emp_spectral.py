"""18 : French 25 100 ( , Onatski ED, , , Bai–Ng). 
 duet emp_i42_competitors.py . results/emp_spectral.json."""
import json, sys
import numpy as np
from replicate_spectral import eigs, er, bai_ng, onatski_ed, growth_ratio, S1, S2, plug

DIR, OUT = sys.argv[1], sys.argv[2]


def read_first_block(path):
    rows, started = [], False
    for line in open(path):
        p = [s.strip() for s in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8:
            started = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif started:
            break
    return np.array(rows)


ff = {}
for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
res = {}
for name, fn in [("25", "25_Portfolios_5x5_Daily.csv"), ("100", "100_Portfolios_10x10_Daily_VW.csv")]:
    A = read_first_block(f"{DIR}/{fn}"); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
    R = A[:, 1:]; R = R[:, ~(R <= -99).any(0)]; rf = np.array([ff[int(d)] for d in A[:, 0]])
    X = R - rf[:, None]; X = (X - X.mean(0)) / X.std(0)
    ev = eigs(X); pl2, pl2s = plug(ev, S2); pl1, pl1s = plug(ev, S1)
    grid = [0.10, 0.13, 0.16, 0.20, 0.25, 0.30, 0.36, 0.44, 0.70, 1.00]
    res[name] = dict(n=int(X.shape[0]), d=int(X.shape[1]), pc1_share=float(ev[0] / ev.sum()), top_eigs=[float(v) for v in ev[:10]],
                     ER=er(ev), GR=growth_ratio(ev), ED=onatski_ed(ev), BN10=bai_ng(X, 10), BN15=bai_ng(X, 15),
                     PL2=pl2, PL1=pl1, PLF=int(pl2 if pl2 < X.shape[1] / 2 else pl1), PL2_by_sigma=pl2s, PL1_by_sigma=pl1s,
                     plug_by_sigma={str(s): plug(ev, [s])[0] for s in grid},
                     transformed_spectrum={str(s): [float(v) for v in (ev / (ev + s ** 2))[:12]] for s in [0.16, 0.30, 0.44]})
    print(name, {k: v for k, v in res[name].items() if k not in ("top_eigs", "transformed_spectrum")}, flush=True)
json.dump(res, open(f"{OUT}/emp_spectral.json", "w"), ensure_ascii=False, indent=1)
