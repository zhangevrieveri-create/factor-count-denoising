"""(2026-12-22 20 ): 98 5% 0, , 20 . French , . 
 oos_signfree.py aligned_block_bootstrap ( , , 20 , 2,000 ), ; 
 , Z'Z Z'X , . 20261222 , oos_signfree.json (1e-9 ). 
 < >/boot_seeds.json. : python boot_seeds.py <duet_litmap > < >"""
import sys, json, numpy as np
DU, OUT = sys.argv[1], sys.argv[2]; DIR = DU + "/data"; SEEDS = [20261222] + list(range(1, 20)); K, L, B = 7, 20, 2000
def rd(path):
    rows, on = [], False
    for line in open(path):
        p = [s.strip() for s in line.strip().split(",")]
        if p and p[0].isdigit() and len(p[0]) == 8: on = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
        elif on: break
    return np.array(rows)
ff = {}
for line in open(DIR + "/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = [float(v) for v in p[1:]]
PAIR = ((1, 3), (2, 3), (3, 4), (3, 7)); res = {}; ref = json.load(open(OUT + "/oos_signfree.json"))
for key, fn in (("25port", "25_Portfolios_5x5_Daily.csv"), ("100port", "100_Portfolios_10x10_Daily_VW.csv")):
    A = rd(DIR + "/" + fn); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; Rm = A[:, 1:]; Rm = Rm[:, ~(Rm <= -99).any(0)]; X = Rm - np.array([ff[int(d)][3] for d in A[:, 0]])[:, None]; T, N = X.shape; TR, TE = 1260, 252; st = list(range(0, T - TR - 1, TE)); prev, Fa = None, []
    for s in st:
        V = np.linalg.eigh(np.cov(X[s:s + TR].T))[1][:, ::-1][:, :K]
        if prev is not None: V = V * np.where((V * prev).sum(0) < 0, -1.0, 1.0)
        prev = V; Fa.append(X[s + TR:s + TR + TE] @ V)
    Xo = np.vstack([X[s + TR:s + TR + TE] for s in st]); Z = np.column_stack([np.ones(len(Xo)), np.vstack(Fa)]); To, nb = len(Xo), int(np.ceil(len(Xo) / L)); cut = To - (nb - 1) * L   # cut
    M = np.einsum("ti,tj->tij", Z, np.column_stack([Z, Xo])).reshape(To, -1); C = np.vstack([np.zeros(M.shape[1]), np.cumsum(M, 0)]); full, part = C[L:] - C[:-L], C[cut:][:To - L + 1] - C[:To - L + 1]
    out = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd); S = np.array([rng.integers(0, To - L + 1, nb) for _ in range(B)]); W = np.zeros((B, To - L + 1)); np.add.at(W, (np.arange(B)[:, None], S[:, :-1]), 1.0); G = (W @ full + part[S[:, -1]]).reshape(B, K + 1, K + 1 + N)
        r = np.column_stack([np.sqrt((np.linalg.solve(G[:, :k + 1, :k + 1], G[:, :k + 1, K + 1:])[:, 0] ** 2).mean(1)) * 252 for k in range(1, K + 1)])
        out.append({"RMS(%d)-RMS(%d)" % (a, b): np.quantile(r[:, a - 1] - r[:, b - 1], [.025, .05, .95, .975]).tolist() for a, b in PAIR})
    for a, b in PAIR: k = "RMS(%d)-RMS(%d)" % (a, b); d = ref[key]["aligned_block_bootstrap"]["diffs"][k]; assert np.allclose(out[0][k], [d["q025_975"][0], d["q05_50_95"][0], d["q05_50_95"][2], d["q025_975"][1]], atol=1e-9), (key, k, out[0][k], d)
    res[key] = dict(seeds=SEEDS, B=B, block=L, quantiles="2.5%, 5%, 95%, 97.5%", by_seed=out, q05_min_max={k: [min(o[k][1] for o in out), max(o[k][1] for o in out)] for k in out[0]}, q025_min_max={k: [min(o[k][0] for o in out), max(o[k][0] for o in out)] for k in out[0]}, q05_below_zero={k: int(sum(o[k][1] < 0 for o in out)) for k in out[0]}, q025_below_zero={k: int(sum(o[k][0] < 0 for o in out)) for k in out[0]})
    print(key, " ", len(SEEDS)); [print("  ", k, "5%% %.4f %.4f, 0 %d ; 2.5%% %.4f %.4f, 0 %d " % (*res[key]["q05_min_max"][k], res[key]["q05_below_zero"][k], *res[key]["q025_min_max"][k], res[key]["q025_below_zero"][k])) for k in out[0]]
json.dump(res, open(OUT + "/boot_seeds.json", "w"), ensure_ascii=False, indent=1); print("DONE")
