"""I4-2 empirical : 25, 100 ( , ). emp_i42.py."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, numpy as np
src = open(_os.path.join(_HERE, "..", "simulation", "I4-2", "i42_full.py")).read()
ns = {"np": np}
exec(src[src.index("def er("):src.index("rng = np.random.default_rng(20261220)")], ns)
src2 = open(_os.path.join(_HERE, "emp_i42.py")).read(); exec(src2[src2.index("def read_first_block"):src2.index("ff = {}")], ns)
import importlib.util
spec = importlib.util.spec_from_file_location("b1", _os.path.join(_HERE, "i42_lib.py")); b1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b1)
OUT, DIR = sys.argv[1], sys.argv[2]
ff = {}
for line in open(f"{DIR}/F-F_Research_Data_Factors_daily.csv"):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: ff[int(p[0])] = float(p[4])
rng = np.random.default_rng(99); res = {}
for name, fn in [("25port", "25_Portfolios_5x5_Daily.csv"), ("100port", "100_Portfolios_10x10_Daily_VW.csv")]:
    A = ns["read_first_block"](f"{DIR}/{fn}"); A = A[(A[:, 0] >= 20061101) & (A[:, 0] <= 20261030)]
    R = A[:, 1:]; R = R[:, ~(R <= -99).any(0)]; rf = np.array([ff[int(d)] for d in A[:, 0]])
    X = R - rf[:, None]; X = (X - X.mean(0)) / X.std(0)
    res[name] = dict(BN=b1.bai_ng(X, kmax=15), ER=ns["er"](X), P90=ns["p90"](X), LB=ns["lb_mle"](X, rng), TN=ns["twonn"](X, rng))
    print(name, res[name], flush=True)
json.dump(res, open(f"{OUT}/emp_i42_competitors.json", "w"), ensure_ascii=False, indent=1)
