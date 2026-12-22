"""A2 (2026-12-22): , . , . 
 ( duet ; , , ): 
 sim:< >:<kind>:<k>:<tau>:<n>:<rep>:raw ( : duet )
 sim:…:std : , ( )
 ( , emp_i42_boot_fuse.py original ): 
 emp:<25|100>:std:< > , ( : 9000 duet original )
 emp:<25|100>:common:< > , 
 : python std_boundary_nets.py <duet_litmap > < jsonl> < …>"""
import sys, os, json, time, numpy as np, torch
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); PJ = os.path.normpath(os.path.join(HERE, "..")); sys.path[:0] = [PJ, PJ + "/duet_lib"]
import i42_lib as b1, replicate_spectral as rs
torch.set_num_threads(1); b1.STEPS = 6000; DU, OUT = sys.argv[1], sys.argv[2]
def low(v): c = Counter(v); t = max(c.values()); return int(min(q for q, n in c.items() if n == t))
def gaps(m, xe, S, NZ):
    al, cp, meds = [], [], []
    for s, z in zip(S, NZ):
        E = np.sort(b1.jac_eigs_learned(m, xe + s * z, float(s)), 1)[:, ::-1]; md = np.median(E, 0); g = md[:-1] - md[1:]; al.append(int(np.argmax(g) + 1)); cp.append(int(np.argmax(g[:10]) + 1)); meds.append(md[:12].round(4).tolist())
    return al, cp, meds
def report(m, loss, xe, x, NZ2, NZ1):
    a2, c2, md = gaps(m, xe, rs.S2, NZ2); a1, c1, _ = gaps(m, xe, rs.S1, NZ1); ev = rs.eigs(x); e = rs.er(ev); cf = [int(np.argmax(((ev / (ev + s * s))[:-1] - (ev / (ev + s * s))[1:])[:10]) + 1) for s in rs.S2]
    return dict(small_all=a2, small_first10=c2, medium_all=a1, medium_first10=c1, KG=low(c2), ER=int(e), FUSE=max(low(c2), int(e)), KG_medium=low(c1), closed_form_first10=cf, loss=float(loss), med_sigma010_first12=md[0])
def sim(batch, kind0, k0, tau0, n0, rep0, how):
    k0, tau0, n0, rep0 = int(k0), float(tau0), int(n0), int(rep0); dom = batch == "i42_strength.json"; b1.D = 50
    J = json.load(open(DU + "/simulation/I4-2/" + batch)); rng = np.random.default_rng(20261221 if dom else 20261220); mk = rs.make_dom if dom else rs.make_data
    for cell in J:
        kind, k, tau, n = cell["kind"], cell["k"], cell["tau"], cell["n"]
        for r, rr in enumerate(cell["reps"]):
            s_tr, Pm = mk(kind, k, n, rng); s_ev, _ = mk(kind, k, 300, rng, Pm); sc = s_tr.std(); x = s_tr / sc + tau * rng.standard_normal(s_tr.shape); xe = s_ev / sc + tau * rng.standard_normal(s_ev.shape)
            NZ1 = [rng.standard_normal((300, 50)) for _ in range(4)]; NZ2 = [rng.standard_normal((300, 50)) for _ in range(4)]
            if (kind, k, tau, n, r) == (kind0, k0, tau0, n0, rep0):
                assert rs.er(rs.eigs(x)) == rr["ER"] and rs.bai_ng(x) == rr["BN"]
                if how == "std": mu, sd = x.mean(0), x.std(0); x = (x - mu) / sd; xe = (xe - mu) / sd
                m, loss = b1.train(x, 10000 + 100 * r + k); d = report(m, loss, xe, x, NZ2, NZ1); d.update(truth=k, stored_small=rr["G2_by_sigma"], stored_medium=rr["G1_by_sigma"], stored_ER=rr["ER"]); return d
            rs.burn_knn(rng, n); rs.burn_knn(rng, n)
def emp(W, how, seed):
    def rd(path):
        rows, on = [], False
        for line in open(path):
            p = [s.strip() for s in line.strip().split(",")]
            if p and p[0].isdigit() and len(p[0]) == 8: on = True; rows.append([int(p[0])] + [float(v) for v in p[1:] if v != ""])
            elif on: break
        return np.array(rows)
    D = DU + "/data"; ff = {}
    for line in open(D + "/F-F_Research_Data_Factors_daily.csv"):
        p = line.strip().split(",")
        if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
    A = rd(D + "/" + {"25": "25_Portfolios_5x5_Daily.csv", "100": "100_Portfolios_10x10_Daily_VW.csv"}[W]); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]; Rm = A[:, 1:]; Rm = Rm[:, ~(Rm <= -99).any(0)]
    X = Rm - np.array([ff[int(d)] for d in A[:, 0]])[:, None]; X = X - X.mean(0); X = X / (X.std(0) if how == "std" else X.std()); n, d = X.shape
    rng = np.random.default_rng(20261220 + (1 if W == "100" else 0)); ev = np.sort(rng.permutation(n)[:300]); tr = np.setdiff1d(np.arange(n), ev); Xtr, Xev = X[tr], X[ev]
    NZ2 = [rng.standard_normal(Xev.shape) for _ in rs.S2]; NZ1 = [rng.standard_normal(Xev.shape) for _ in rs.S1]
    m, loss = b1.train(Xtr, int(seed)); r = report(m, loss, Xev, Xtr, NZ2, NZ1); o = json.load(open(DU + "/empirical/emp_i42_boot_fuse_%s .json" % W))["original"]
    r.update(d=d, sd_range=[float(X.std(0).min()), float(X.std(0).max())], stored_small=o["gaps2"], stored_medium=o["gaps1"], stored_ER=o["ER"], stored_loss=o["loss"]); return r
done = {json.loads(l)["task"] for l in open(OUT)} if os.path.exists(OUT) else set()
for task in sys.argv[3:]:
    if task in done: print(" ", task); continue
    t = time.time(); a = task.split(":"); r = sim(*a[1:]) if a[0] == "sim" else emp(*a[1:]); r = dict(task=task, **r, secs=round(time.time() - t))
    open(OUT, "a").write(json.dumps(r, ensure_ascii=False) + "\n"); print(task, "| 10", r["small_first10"], " ", r["small_all"], "| 10", r["medium_first10"], "| ER", r["ER"], "| 1", r["FUSE"], "| ", r["stored_small"], r["stored_medium"], "| ", r["secs"], flush=True)
print("DONE")
