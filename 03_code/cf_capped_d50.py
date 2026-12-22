"""10 ( , ), 222 . 
 replicate_spectral.py . results/cf_capped_d50.json. torch. 
 : python cf_capped_d50.py <duet simulation/I4-2 >"""
import json, os, sys
from collections import Counter
import numpy as np
import replicate_spectral as rs
HERE = os.path.dirname(os.path.abspath(__file__))
rs.SRC = sys.argv[1]
_old = rs.new_estimators


def mode_low(v):
    c = Counter(v); top = max(c.values()); return int(min(q for q, n in c.items() if n == top))


def new_estimators(x):
    out = _old(x); ev = rs.eigs(x); caps = []
    for s in rs.S2:
        mu = ev / (ev + s ** 2); caps.append(int(np.argmax((mu[:-1] - mu[1:])[:10]) + 1))
    out["PLcap_by_sigma"] = caps; out["PLcap"] = mode_low(caps)
    return out


rs.new_estimators = new_estimators
res = rs.run_full_like("i42_full.json", 20261220, False) + rs.run_full_like("i42_strength.json", 20261221, True) + rs.run_val()
assert all(r["match"] for r in res), "data reconstruction mismatch"
json.dump(res, open(os.path.join(HERE, "results", "cf_capped_d50.json"), "w"), ensure_ascii=False)


def tab(rows, label):
    n = len(rows)
    print("%-34s n=%3d  PLF(old)=%3d  PLcap=%3d  over(old)=%3d over(cap)=%3d under(cap)=%3d  ER=%3d  FUSE=%3d  max(PLcap,ER)=%3d" % (
        label, n, sum(r["PLF"] == r["k"] for r in rows), sum(r["PLcap"] == r["k"] for r in rows),
        sum(r["PLF"] > r["k"] for r in rows), sum(r["PLcap"] > r["k"] for r in rows), sum(r["PLcap"] < r["k"] for r in rows),
        sum(r["ER"] == r["k"] for r in rows), sum(r["FUSE"] == r["k"] for r in rows),
        sum(max(r["PLcap"], r["ER"]) == r["k"] for r in rows)))


tab(res, "all 222")
tab([r for r in res if r["kind"] == "linear"], "linear")
tab([r for r in res if r["kind"] == "nonlinear"], "nonlinear")
tab([r for r in res if r["kind"] == "nonlinear" and r["dominant"]], "nonlinear, dominant")
tab([r for r in res if r["kind"] == "nonlinear" and not r["dominant"]], "nonlinear, similar")
tab([r for r in res if r["kind"] == "nonlinear" and r["k"] == 1], "nonlinear k=1")
print("nonlinear k=1 PLcap values", Counter(r["PLcap"] for r in res if r["kind"] == "nonlinear" and r["k"] == 1))
print("nonlinear dominant PLcap-k", Counter(r["PLcap"] - r["k"] for r in res if r["kind"] == "nonlinear" and r["dominant"]))
