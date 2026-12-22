"""18 (02_plan/ _ _2026-12-21.md). 

 : python recheck_newrule.py val 30 , duet i42_val.py 
 python recheck_newrule.py emp 98 27 , emp_i42_boot_fuse.py 
 ( , KMAX ) , duet . 
 results/recheck/{val,emp}.jsonl, ."""
import json, os, sys, time, math
from collections import Counter
import numpy as np, torch
torch.set_num_threads(3)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "duet_lib"))
import i42_lib as b1
DUET = os.path.normpath(os.path.join(HERE, "..", "..", "first_round", "first_round", "duet_litmap"))
OUTD = os.path.join(HERE, "results", "recheck"); os.makedirs(OUTD, exist_ok=True)
S2 = list(np.geomspace(0.1, 2.0, 14)[:4]); S1 = list(np.geomspace(0.25, 2.0, 12)[:4])
STR = np.array([1, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06]); KMAX = 10
b1.STEPS = 6000


def mode_low(v):
    c = Counter(v); top = max(c.values()); return int(min(q for q, cnt in c.items() if cnt == top))


def er(x, kmax=10):
    ev = np.linalg.eigvalsh(np.cov(x.T))[::-1]; return int(np.argmax(ev[:kmax] / ev[1:kmax + 1]) + 1)


def gap_from(m, ys, sigs):
    """ys: . , KMAX , ."""
    gs, gc, meds = [], [], []
    for s, y in zip(sigs, ys):
        E = np.sort(b1.jac_eigs_learned(m, y, float(s)), 1)[:, ::-1]
        med = np.median(E, 0); g = med[:-1] - med[1:]
        gs.append(int(np.argmax(g) + 1)); gc.append(int(np.argmax(g[:KMAX]) + 1)); meds.append([round(float(v), 4) for v in med])
    return gs, gc, meds


def record(m, ys2, ys1, x, d):
    g2s, g2c, med2 = gap_from(m, ys2, S2); g1s, g1c, med1 = gap_from(m, ys1, S1)
    g2 = Counter(g2s).most_common(1)[0][0]; g1 = Counter(g1s).most_common(1)[0][0]; e = er(x)
    kgn = mode_low(g2c)
    return dict(G2=int(g2), G1=int(g1), ER=e, G2_by_sigma=g2s, G1_by_sigma=g1s, G2cap_by_sigma=g2c, G1cap_by_sigma=g1c,
                KG_old=int(g2 if g2 < d / 2 else g1), FUSE_old=int(max(g2 if g2 < d / 2 else g1, e)),
                KG_new=kgn, FUSE_new=int(max(kgn, e)), med_S2=med2, med_S1=med1)


def run_val():
    path = os.path.join(OUTD, "val.jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path):
            u = json.loads(line); done[(u["cell"], u["rep"])] = u
    ref = json.load(open(os.path.join(DUET, "simulation", "I4-2", "i42_val.json")))
    _orig = b1.make_data

    def make(kind, k, n, rng, params=None, dom=False):
        if params is None:
            _, params = _orig(kind, k, 0.1, 10, rng)
            if dom:
                if kind == "linear": params["L"] = params["L"] * STR[:k]
                else: params["W1"] = params["W1"] * STR[:k]
        return _orig(kind, k, 0.1, n, rng, params)

    def noise(shape, typ, tau, rng, tvec=None):
        if typ == "gauss": return tau * rng.standard_normal(shape)
        if typ == "het": return tvec[None, :] * rng.standard_normal(shape)
        if typ == "t3": return tau * rng.standard_t(3, shape) / np.sqrt(3)

    cells = [("nonlinear", 7, False, "gauss", 0.1, 5000), ("nonlinear", 7, False, "gauss", 0.3, 5000), ("nonlinear", 5, False, "gauss", 0.3, 2000),
             ("nonlinear", 3, True, "gauss", 0.1, 5000), ("nonlinear", 5, True, "gauss", 0.3, 5000), ("linear", 5, True, "gauss", 0.3, 5000),
             ("linear", 3, False, "het", None, 5000), ("nonlinear", 3, False, "t3", 0.2, 5000), ("nonlinear", 7, True, "gauss", 0.1, 5000), ("linear", 1, False, "gauss", 0.1, 5000)]
    rng = np.random.default_rng(55555)
    for ci, (kind, k, dom, typ, tau, n) in enumerate(cells):
        for r in range(3):
            t0 = time.time()
            # i42_val.py : , ,
            s_tr, P = make(kind, k, n, rng, dom=dom); s_ev, _ = make(kind, k, 300, rng, P)
            sc = s_tr.std(); tvec = rng.uniform(0.05, 0.5, 50) if typ == "het" else None
            x = s_tr / sc + noise(s_tr.shape, typ, tau, rng, tvec); xe = s_ev / sc + noise(s_ev.shape, typ, tau, rng, tvec)
            ys2 = [xe + s * rng.standard_normal(xe.shape) for s in S2]; ys1 = [xe + s * rng.standard_normal(xe.shape) for s in S1]
            if (ci, r) in done: continue
            m, loss = b1.train(x, 40000 + 10 * r + k)
            rec = record(m, ys2, ys1, x, 50)
            rec.update(cell=ci, rep=r, kind=kind, k=k, dominant=dom, noise=typ, tau=tau, n=n, BN=int(b1.bai_ng(x)), loss=loss,
                       duet=ref[ci]["reps"][r])
            rec["match_duet"] = all(rec[q] == ref[ci]["reps"][r][q] for q in ("G2", "G1", "ER", "BN"))
            open(path, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"val cell={ci} rep={r} {kind} k={k} dom={dom} {typ} tau={tau} n={n}: G2={rec['G2_by_sigma']} cap={rec['G2cap_by_sigma']} "
                  f"G1={rec['G1_by_sigma']} ER={rec['ER']} FUSE_old={rec['FUSE_old']} KG_new={rec['KG_new']} FUSE_new={rec['FUSE_new']} "
                  f"duet={ref[ci]['reps'][r]} match={rec['match_duet']} t={time.time()-t0:.0f}s", flush=True)
    print("VAL DONE", flush=True)


def run_emp():
    path = os.path.join(OUTD, "emp.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path): done.add(json.loads(line)["which"])
    DIR = os.path.join(DUET, "data")
    ref = json.load(open(os.path.join(DUET, "empirical", "emp_i42_boot_fuse_100port.json")))

    def read_first_block(p):
        rows, started = [], False
        for line in open(p):
            q = [s.strip() for s in line.strip().split(",")]
            if q and q[0].isdigit() and len(q[0]) == 8:
                started = True; rows.append([int(q[0])] + [float(v) for v in q[1:] if v != ""])
            elif started:
                break
        return np.array(rows)

    ff = {}
    for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
        p = line.strip().split(",")
        if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
    A = read_first_block(f"{DIR}/100_Portfolios_10x10_Daily_VW.csv"); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
    R = A[:, 1:]; R = R[:, ~(R <= -99).any(0)]
    rf = np.array([ff[int(dd)] for dd in A[:, 0]])
    X = R - rf[:, None]; X = (X - X.mean(0)) / X.std(0); n, d = X.shape
    rng = np.random.default_rng(20261220 + 1)
    ev = np.sort(rng.permutation(n)[:300]); tr = np.setdiff1d(np.arange(n), ev); Xtr, Xev = X[tr], X[ev]
    NZ2 = [rng.standard_normal(Xev.shape) for _ in S2]; NZ1 = [rng.standard_normal(Xev.shape) for _ in S1]
    ys2 = [Xev + s * z for s, z in zip(S2, NZ2)]; ys1 = [Xev + s * z for s, z in zip(S1, NZ1)]
    L = 20; nb = int(np.ceil(len(Xtr) / L))
    idxs = []
    for bi in range(28):   # 27
        starts = rng.integers(0, len(Xtr) - L, nb); idxs.append(np.concatenate([np.arange(s, s + L) for s in starts])[: len(Xtr)])
    jobs = [("original", Xtr, 9000, ref["original"]), ("boot27", Xtr[idxs[27]], 9100 + 27, ref["boots"][27]),
            ("boot20", Xtr[idxs[20]], 9100 + 20, ref["boots"][20])]   # boot20 ,
    for which, xtrain, seed, rf_ in jobs:
        if which in done: continue
        t0 = time.time()
        m, loss = b1.train(xtrain, seed)
        rec = record(m, ys2, ys1, xtrain, d); rec.update(which=which, n=int(n), d=int(d), loss=loss, duet=rf_)
        rec["match_duet"] = bool(rec["G2_by_sigma"] == rf_["gaps2"] and rec["G1_by_sigma"] == rf_["gaps1"] and rec["ER"] == rf_["ER"])
        open(path, "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"emp {which}: G2={rec['G2_by_sigma']} cap={rec['G2cap_by_sigma']} G1={rec['G1_by_sigma']} cap1={rec['G1cap_by_sigma']} ER={rec['ER']} "
              f"FUSE_old={rec['FUSE_old']} KG_new={rec['KG_new']} FUSE_new={rec['FUSE_new']} duet gaps2={rf_['gaps2']} loss={loss:.4f}/{rf_['loss']:.4f} "
              f"match={rec['match_duet']} t={time.time()-t0:.0f}s", flush=True)
    print("EMP DONE", flush=True)


if __name__ == "__main__":
    {"val": run_val, "emp": run_emp}[sys.argv[1]]()
