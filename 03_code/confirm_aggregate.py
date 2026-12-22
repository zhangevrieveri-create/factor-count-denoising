"""( 02_plan/ _ _2026-12-20.md). 
 : python confirm_aggregate.py results/confirm [out.json]
 jsonl, : FUSE , d Total; ."""
import json, sys, glob, os
from collections import defaultdict

METHODS = ["FUSE", "KG", "PLF", "ER", "GR", "ED", "BN"]


def load(outdir):
    rows = []
    for f in sorted(glob.glob(os.path.join(outdir, "confirm_part*of*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    seen = {}
    for r in rows:
        seen[(r["d"], r["cell"], r["rep"])] = r
    return list(seen.values())


def kg(r):
    return r["G1"] if r["G2"] >= r["d"] / 2 else r["G2"]


def est(r, m):
    return kg(r) if m == "KG" else r[m]


def label(r):
    s = "nonlinear" if r["kind"] == "nonlinear" else "linear"
    s += f" k={r['k']} " + ("dominant" if r["dominant"] else "equal")
    if r["noise"] == "t3":
        s += " t3"
    elif r["noise"] == "het":
        s += " heteroskedastic"
    if r["tau"] is not None:
        s += f" τ={r['tau']}"
    return s


def group(r):
    if r["kind"] == "linear":
        return "linear"
    if r["dominant"]:
        return "nonlinear_dominant"
    return "nonlinear_equal"


def main():
    outdir = sys.argv[1]
    rows = load(outdir)
    for r in rows:
        assert r["FUSE"] == max(kg(r), r["ER"]), r
    out = {"n_runs": len(rows)}
    print(f"runs = {len(rows)}")

    #
    cells = defaultdict(list)
    for r in rows:
        cells[(r["d"], r["cell"])].append(r)
    out["cells"] = []
    print("\n ( )")
    print("d | | | R | " + " | ".join(METHODS))
    for key in sorted(cells):
        rs = cells[key]
        hits = {m: sum(est(r, m) == r["k"] for r in rs) for m in METHODS}
        wrong = {m: sorted({est(r, m) for r in rs if est(r, m) != r["k"]}) for m in METHODS}
        out["cells"].append({"d": key[0], "cell": key[1], "label": label(rs[0]), "k": rs[0]["k"],
                             "R": len(rs), "hits": hits, "wrong": wrong,
                             "pc1_share_mean": sum(r["pc1_share"] for r in rs) / len(rs)})
        print(f"{key[0]} | {key[1]} | {label(rs[0])} | {len(rs)} | " +
              " | ".join(f"{hits[m]}" + (f"({','.join(map(str, wrong[m]))})" if wrong[m] else "") for m in METHODS))

    # d, , Total
    def tally(sel):
        rs = [r for r in rows if sel(r)]
        t = {"n": len(rs)}
        for m in METHODS:
            t[m] = sum(est(r, m) == r["k"] for r in rs)
            t[m + "_under"] = sum(est(r, m) < r["k"] for r in rs)
            t[m + "_over"] = sum(est(r, m) > r["k"] for r in rs)
        return t

    out["by_d"] = {}
    print("\n d")
    for d in sorted({r["d"] for r in rows}):
        t = tally(lambda r: r["d"] == d)
        out["by_d"][d] = t
        print(d, t["n"], {m: t[m] for m in METHODS})
    out["by_group"] = {}
    print("\n ")
    for g in ["linear", "nonlinear_equal", "nonlinear_dominant"]:
        for d in sorted({r["d"] for r in rows}) + ["all"]:
            t = tally(lambda r: group(r) == g and (d == "all" or r["d"] == d))
            out["by_group"][f"{g}|{d}"] = t
            print(g, d, t["n"], {m: t[m] for m in METHODS})
    t = tally(lambda r: True)
    out["total"] = t
    print("\nTotal", t["n"], {m: t[m] for m in METHODS})
    print(" / ", {m: (t[m + "_under"], t[m + "_over"]) for m in METHODS})

    # : FUSE
    out["paired"] = {}
    print("\n (FUSE , / FUSE , )")
    for m in METHODS[1:]:
        a = sum(r["FUSE"] == r["k"] and est(r, m) != r["k"] for r in rows)
        b = sum(r["FUSE"] != r["k"] and est(r, m) == r["k"] for r in rows)
        out["paired"][m] = [a, b]
        print(m, a, b)

    # : nonlinear KG PLF
    nl = [r for r in rows if r["kind"] == "nonlinear"]
    out["nonlinear_KG_vs_PLF"] = {"n": len(nl), "KG": sum(kg(r) == r["k"] for r in nl),
                                  "PLF": sum(r["PLF"] == r["k"] for r in nl)}
    print("\nnonlinear KG PLF", out["nonlinear_KG_vs_PLF"])
    # FUSE
    fails = [r for r in rows if r["FUSE"] != r["k"]]
    out["fuse_fail"] = [{k: r[k] for k in ["d", "cell", "rep", "k", "G2", "G1", "G2_by_sigma", "G1_by_sigma",
                                           "FUSE", "ER", "GR", "ED", "BN", "PLF"]} | {"label": label(r)} for r in fails]
    print("\nFUSE ")
    for f in out["fuse_fail"]:
        print(f)
    #
    fb = [r for r in rows if r["G2"] >= r["d"] / 2]
    out["fallback"] = {"n": len(fb), "correct_after": sum(r["G1"] == r["k"] for r in fb)}
    print("\n ", out["fallback"])
    if len(sys.argv) > 2:
        json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
