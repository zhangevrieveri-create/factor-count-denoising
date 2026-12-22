"""18 : duet . 

 : duet (i42_full.py, i42_strength.py, i42_val.py) , 
 json ER, BN, P90 , x : 
 PL2 / PL1 / PLF: lambda/(lambda+sigma^2), G2 / G1 ; 
 PLF duet (PL2 >= 25 PL1). 
 ED: Onatski (2010) (rmax = 10). 
 GR: Ahn–Horenstein (2013) (kmax = 10). 
 torch. results/replicate_spectral.json."""
import json, math, sys
from collections import Counter
import numpy as np

SRC = OUT = None           # : duet_litmap/simulation/I4-2
D = 50
S1 = list(np.geomspace(0.25, 2.0, 12)[:4]); S2 = list(np.geomspace(0.1, 2.0, 14)[:4])
STR = np.array([1, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06])


def make_data(kind, k, n, rng, params=None):
    if params is None:
        if kind == "linear":
            params = dict(L=rng.standard_normal((D, k)))
        else:
            params = dict(W1=rng.standard_normal((64, k)) * 1.5, b1=rng.standard_normal(64) * 0.5,
                          W2=rng.standard_normal((D, 64)) / 8)
    f = rng.standard_normal((n, k))
    if kind == "linear":
        s = f @ params["L"].T
    else:
        s = np.tanh(f @ params["W1"].T + params["b1"]) @ params["W2"].T
    return s, params


def make_dom(kind, k, n, rng, params=None, dom=True):
    if params is None:
        _, params = make_data(kind, k, 10, rng)
        if dom:
            if kind == "linear": params["L"] = params["L"] * STR[:k]
            else: params["W1"] = params["W1"] * STR[:k]
    return make_data(kind, k, n, rng, params)


def eigs(x):
    return np.linalg.eigvalsh(np.cov(x.T))[::-1]


def er(ev, kmax=10):
    return int(np.argmax(ev[:kmax] / ev[1:kmax + 1]) + 1)


def p90(ev):
    return int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)


def bai_ng(x, kmax=10):
    Nn, T = x.shape[1], x.shape[0]
    xc = x - x.mean(0)
    ev = np.linalg.eigvalsh(xc.T @ xc / T)[::-1]
    V = [ev[k:].sum() / Nn for k in range(kmax + 1)]
    ic = [math.log(V[k]) + k * (Nn + T) / (Nn * T) * math.log(min(Nn, T)) for k in range(kmax + 1)]
    return int(np.argmin(ic))


def plug(ev, sigs):
    ks = []
    for s in sigs:
        mu = ev / (ev + s ** 2); ks.append(int(np.argmax(mu[:-1] - mu[1:]) + 1))
    return Counter(ks).most_common(1)[0][0], ks


def onatski_ed(ev, rmax=10, iters=20):
    j = rmax + 1; r = None
    for _ in range(iters):
        y = ev[j - 1:j + 4]; xx = (np.arange(j - 1, j + 4)) ** (2 / 3)
        beta = np.polyfit(xx, y, 1)[0]; delta = 2 * abs(beta)
        diffs = ev[:rmax] - ev[1:rmax + 1]
        idx = np.where(diffs >= delta)[0]
        rn = int(idx.max() + 1) if len(idx) else 0
        if rn == r: break
        r = rn; j = r + 1
    return r


def growth_ratio(ev, kmax=10):
    m = len(ev)
    V = np.array([ev[k:].sum() for k in range(m)])
    gr = [math.log(V[k - 1] / V[k]) / math.log(V[k] / V[k + 1]) for k in range(1, kmax + 1)]
    return int(np.argmax(gr) + 1)


def new_estimators(x):
    ev = eigs(x)
    pl2, pl2s = plug(ev, S2); pl1, pl1s = plug(ev, S1)
    return dict(PL2=pl2, PL1=pl1, PLF=int(pl2 if pl2 < 25 else pl1), PL2_by_sigma=pl2s, PL1_by_sigma=pl1s,
                ED=onatski_ed(ev), GR=growth_ratio(ev), ER_re=er(ev), BN_re=bai_ng(x), P90_re=p90(ev),
                top_eigs=[float(v) for v in ev[:10]], pc1_share=float(ev[0] / ev.sum()))


def burn_gap(rng, n_sig):
    for _ in range(n_sig): rng.standard_normal((300, D))


def burn_knn(rng, n):
    rng.choice(n, min(1500, n), replace=False)


def run_full_like(json_name, seed, dom):
    J = json.load(open(f"{SRC}/{json_name}"))
    rng = np.random.default_rng(seed); out = []; mism = 0
    for cell in J:
        kind, k, tau, n = cell["kind"], cell["k"], cell["tau"], cell["n"]
        for rr in cell["reps"]:
            if dom:
                s_tr, P = make_dom(kind, k, n, rng); s_ev, _ = make_dom(kind, k, 300, rng, P)
            else:
                s_tr, P = make_data(kind, k, n, rng); s_ev, _ = make_data(kind, k, 300, rng, P)
            sc = s_tr.std(); x = s_tr / sc + tau * rng.standard_normal(s_tr.shape); rng.standard_normal(s_ev.shape)
            burn_gap(rng, 4)
            if rr["retrain"]: burn_gap(rng, 4)
            burn_gap(rng, 4)
            ne = new_estimators(x)
            burn_knn(rng, n); burn_knn(rng, n)
            ok = (ne["ER_re"] == rr["ER"]) and (ne["BN_re"] == rr["BN"]) and (ne["P90_re"] == rr["P90"])
            mism += (not ok)
            out.append(dict(batch=json_name, kind=kind, k=k, tau=tau, n=n, dominant=dom, noise="gauss", match=bool(ok),
                            G1=rr["G1"], G2=rr["G2"], ER=rr["ER"], BN=rr["BN"], P90=rr["P90"], LB=rr["LB"], TN=rr["TN"],
                            FUSE=int(max(rr["G2"] if rr["G2"] < 25 else rr["G1"], rr["ER"])), **ne))
    print(json_name, " ", len(out), " json ", mism, flush=True)
    return out


def run_val():
    J = json.load(open(f"{SRC}/i42_val.json"))
    rng = np.random.default_rng(55555); out = []; mism = 0
    for cell in J:
        kind, k, dom, typ, tau, n = cell["kind"], cell["k"], cell["dominant"], cell["noise"], cell["tau"], cell["n"]
        for rr in cell["reps"]:
            s_tr, P = make_dom(kind, k, n, rng, dom=dom); s_ev, _ = make_dom(kind, k, 300, rng, P, dom=dom)
            sc = s_tr.std(); tvec = rng.uniform(0.05, 0.5, 50) if typ == "het" else None
            def noise(shape):
                if typ == "gauss": return tau * rng.standard_normal(shape)
                if typ == "het": return tvec[None, :] * rng.standard_normal(shape)
                if typ == "t3": return tau * rng.standard_t(3, shape) / np.sqrt(3)
            x = s_tr / sc + noise(s_tr.shape); noise(s_ev.shape)
            burn_gap(rng, 4); burn_gap(rng, 4)
            ne = new_estimators(x)
            ok = (ne["ER_re"] == rr["ER"]) and (ne["BN_re"] == rr["BN"])
            mism += (not ok)
            out.append(dict(batch="i42_val.json", kind=kind, k=k, tau=tau, n=n, dominant=dom, noise=typ, match=bool(ok),
                            G1=rr["G1"], G2=rr["G2"], ER=rr["ER"], BN=rr["BN"], FUSE=rr["FUSE"], **ne))
    print("i42_val.json ", len(out), " json ", mism, flush=True)
    return out


if __name__ == "__main__":
    SRC, OUT = sys.argv[1], sys.argv[2]
    res = run_full_like("i42_full.json", 20261220, False) + run_full_like("i42_strength.json", 20261221, True) + run_val()
    json.dump(res, open(f"{OUT}/replicate_spectral.json", "w"), ensure_ascii=False)
    def tab(rows, label):
        ms = ["G2", "G1", "FUSE", "PL2", "PL1", "PLF", "ER", "ED", "GR", "BN"]
        print(f"{label:38s} n={len(rows):3d} " + " ".join(f"{m}={sum(r[m] == r['k'] for r in rows):3d}" for m in ms), flush=True)
    for b in ["i42_full.json", "i42_strength.json", "i42_val.json"]:
        for kind in ["linear", "nonlinear"]:
            tab([r for r in res if r["batch"] == b and r["kind"] == kind], f"{b} {kind}")
    tab([r for r in res if r["batch"] != "i42_val.json"], " ＋dominant (192)")
    tab([r for r in res if r["batch"] == "i42_val.json"], " (30)")
    tab(res, "Total（222）")
