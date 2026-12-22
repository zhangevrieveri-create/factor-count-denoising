"""Aggregate confirmation round 3 (results/confirm3/*.jsonl).

Reads every record, checks completeness against the frozen design, and reports
hits by group / dimension / cell for the new rule (gap among the first 10
positions, ties toward the smaller value, no fallback), the old rule on the same
data, and the competitors. Writes results/confirm3_summary.json.
"""
import glob
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "confirm3")
METH = ["FUSE_new", "KG_new", "FUSE_old", "KG_old", "PLF", "ER", "GR", "ED", "BN"]


def load(prefix):
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, prefix + "_part*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def key(r):
    return (r["d"], r["hw"], r["cell"], r["rep"])


def hits(rows, m):
    return sum(int(r[m] == r["k"]) for r in rows)


def desc(r):
    return "%s k=%d %s %s tau=%s" % (
        r["kind"], r["k"], "dom" if r["dominant"] else "bal", r["noise"], r["tau"])


def main():
    out = {}
    A, B = load("A"), load("B")
    for name, rows, expect in (("A", A, 120), ("B", B, 24)):
        keys = [key(r) for r in rows]
        assert len(keys) == len(set(keys)), name + ": duplicated records"
        print("group %s: %d records (expected %d)" % (name, len(rows), expect))
        assert len(rows) == expect

    # ---- group A, by d ----
    print("\n== group A: hits out of 60 per d ==")
    print("d    " + "  ".join("%8s" % m for m in METH))
    for d in (100, 200):
        rows = [r for r in A if r["d"] == d]
        h = {m: hits(rows, m) for m in METH}
        out["A_d%d" % d] = {"n": len(rows), "hits": h}
        print("%-4d " % d + "  ".join("%8d" % h[m] for m in METH))
    hA = {m: hits(A, m) for m in METH}
    out["A_all"] = {"n": len(A), "hits": hA}
    print("all  " + "  ".join("%8d" % hA[m] for m in METH))

    # ---- gap alone: under / over ----
    print("\n== gap alone (new rule): correct / under / over, max estimate ==")
    for name, rows in (("A d=100", [r for r in A if r["d"] == 100]),
                       ("A d=200", [r for r in A if r["d"] == 200]), ("B", B)):
        c = Counter("ok" if r["KG_new"] == r["k"] else
                    ("under" if r["KG_new"] < r["k"] else "over") for r in rows)
        mx = max(r["KG_new"] for r in rows)
        out["gap_" + name.replace(" ", "_")] = dict(c, max=mx)
        print("%-8s ok=%d under=%d over=%d max=%d" % (name, c["ok"], c["under"], c["over"], mx))
    print("gap (old rule) max estimate, A: d=100 %d, d=200 %d; B: %d" % (
        max(r["KG_old"] for r in A if r["d"] == 100),
        max(r["KG_old"] for r in A if r["d"] == 200),
        max(r["KG_old"] for r in B)))

    # ---- by design slice, group A ----
    print("\n== group A by slice (hits / n) ==")
    slices = {
        "linear": lambda r: r["kind"] == "linear",
        "nonlinear, similar strength": lambda r: r["kind"] == "nonlinear" and not r["dominant"],
        "nonlinear, dominant": lambda r: r["kind"] == "nonlinear" and r["dominant"],
    }
    for d in (100, 200):
        for sname, f in slices.items():
            rows = [r for r in A if r["d"] == d and f(r)]
            h = {m: hits(rows, m) for m in METH}
            out["A_d%d_%s" % (d, sname)] = {"n": len(rows), "hits": h}
            print("d=%d %-28s n=%2d  " % (d, sname, len(rows)) +
                  " ".join("%s=%d" % (m, h[m]) for m in METH))

    # ---- cell-level, group A ----
    print("\n== group A by cell (hits out of 4) ==")
    for d in (100, 200):
        cells = defaultdict(list)
        for r in A:
            if r["d"] == d:
                cells[r["cell"]].append(r)
        for c in sorted(cells):
            rows = cells[c]
            print("d=%d cell %2d %-34s " % (d, c, desc(rows[0])) +
                  " ".join("%s=%d" % (m, hits(rows, m)) for m in METH) +
                  "  KG_new=%s" % sorted(r["KG_new"] for r in rows))

    # ---- errors of the new and old fused rule ----
    print("\n== every miss of FUSE_new or FUSE_old ==")
    miss = []
    for r in A + B:
        if r["FUSE_new"] != r["k"] or r["FUSE_old"] != r["k"]:
            m = {x: r[x] for x in ("d", "hw", "cell", "rep", "k", "FUSE_new", "KG_new",
                                   "FUSE_old", "KG_old", "ER", "GR", "ED", "BN",
                                   "G2_by_sigma", "G2cap_by_sigma", "G1_by_sigma", "G1cap_by_sigma")}
            m["desc"] = desc(r)
            miss.append(m)
            print(m)
    out["misses"] = miss

    # ---- new vs old, paired ----
    for name, rows in (("A", A), ("B", B)):
        only_new = sum(int(r["FUSE_new"] == r["k"] and r["FUSE_old"] != r["k"]) for r in rows)
        only_old = sum(int(r["FUSE_new"] != r["k"] and r["FUSE_old"] == r["k"]) for r in rows)
        differ = sum(int(r["FUSE_new"] != r["FUSE_old"]) for r in rows)
        out["paired_" + name] = {"only_new": only_new, "only_old": only_old, "differ": differ}
        print("\ngroup %s: new right & old wrong %d; old right & new wrong %d; estimates differ %d"
              % (name, only_new, only_old, differ))

    # ---- group B by cell ----
    print("\n== group B (d=200) by generator width and cell (hits out of 2) ==")
    for hw in (32, 128):
        rows_hw = [r for r in B if r["hw"] == hw]
        h = {m: hits(rows_hw, m) for m in METH}
        out["B_hw%d" % hw] = {"n": len(rows_hw), "hits": h}
        print("hw=%d all (n=%d): " % (hw, len(rows_hw)) + " ".join("%s=%d" % (m, h[m]) for m in METH))
        cells = defaultdict(list)
        for r in rows_hw:
            cells[r["cell"]].append(r)
        for c in sorted(cells):
            rows = cells[c]
            print("  cell %2d %-34s " % (c, desc(rows[0])) +
                  " ".join("%s=%d" % (m, hits(rows, m)) for m in METH) +
                  "  KG_new=%s KG_old=%s" % (sorted(r["KG_new"] for r in rows),
                                             sorted(r["KG_old"] for r in rows)))

    # ---- frozen reading ----
    best_comp = {d: max(hits([r for r in A if r["d"] == d], m) for m in ("ER", "GR", "ED", "BN"))
                 for d in (100, 200)}
    not_worse = hA["FUSE_new"] >= hA["FUSE_old"] and all(
        out["A_d%d" % d]["hits"]["FUSE_new"] >= out["A_d%d" % d]["hits"]["FUSE_old"] for d in (100, 200))
    max_gap = max(r["KG_new"] for r in A + B)
    out["reading"] = {"new_not_worse_than_old_in_A": bool(not_worse),
                      "max_gap_estimate_new": max_gap, "best_competitor_by_d": best_comp,
                      "adopt": bool(not_worse and max_gap <= 8)}
    print("\nfrozen reading:", out["reading"])
    with open(os.path.join(HERE, "results", "confirm3_summary.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
