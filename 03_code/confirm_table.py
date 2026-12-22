"""( 1) . 
 : python confirm_table.py [out.tex]
 results/confirm/confirm_part*.jsonl( 256, d=100, 200); results/confirm2/confirm2_part*.jsonl(d=200, 512); 
 results/confirm3/A_part*.jsonl( , d=100, 200 60 )."""
import json, glob, sys
from confirm_aggregate import kg, est, group, label, METHODS

def load(pat):
    seen = {}
    for f in sorted(glob.glob(pat)):
        for line in open(f):
            if line.strip():
                r = json.loads(line); seen[(r["d"], r["cell"], r["rep"])] = r
    return list(seen.values())

r1 = load("results/confirm/confirm_part*of*.jsonl"); r2 = load("results/confirm2/confirm2_part*of*.jsonl")
blocks = [("$d=100$, width 256", [r for r in r1 if r["d"] == 100]),
          ("$d=200$, width 256", [r for r in r1 if r["d"] == 200]),
          ("$d=200$, width 512", r2)]
GR = [("Linear", "linear"), ("Nonlinear, similar strength", "nonlinear_equal"), ("Nonlinear, dominant factor", "nonlinear_dominant")]
L = []
for name, rows in blocks:
    print("\n##", name, "runs =", len(rows))
    L.append(r"\multicolumn{9}{l}{\textit{" + name + r"}}\\")
    for en, zh in GR + [("All designs", None)]:
        rs = [r for r in rows if zh is None or group(r) == zh]
        h = {m: sum(est(r, m) == r["k"] for r in rs) for m in METHODS}
        print(f"  {en:30s} n={len(rs):3d} " + " ".join(f"{m}={h[m]}" for m in METHODS))
        L.append(f"\\quad {en} & {len(rs)} & " + " & ".join(str(h[m]) for m in METHODS) + r"\\")
    t = {m: (sum(est(r, m) < r["k"] for r in rows), sum(est(r, m) > r["k"] for r in rows)) for m in METHODS}
    print(" / ", t)
    fails = [(r["cell"], r["rep"], label(r), r["G2"], r["G1"], r["ER"], r["FUSE"]) for r in rows if r["FUSE"] != r["k"]]
    print(" FUSE ", len(fails)); [print("    ", f) for f in fails[:40]]
    kgf = [(r["cell"], r["rep"], label(r), kg(r), r["ER"]) for r in rows if kg(r) != r["k"] and r["FUSE"] == r["k"]]
    print(" KG FUSE ", len(kgf)); [print("    ", f) for f in kgf[:40]]
    fb = [r for r in rows if r["G2"] >= r["d"] / 2]
    print(" ", len(fb), " ", sum(r["G1"] == r["k"] for r in fb))
    print(" FUSE/KG/ER:", {c: (sum(r["FUSE"] == r["k"] for r in rows if r["cell"] == c), sum(kg(r) == r["k"] for r in rows if r["cell"] == c), sum(r["ER"] == r["k"] for r in rows if r["cell"] == c), sum(1 for r in rows if r["cell"] == c)) for c in sorted({r["cell"] for r in rows})})
    if "nonlinear_dominant" in {group(r) for r in rows}:
        dom = [r for r in rows if group(r) == "nonlinear_dominant"]
        print(" nonlineardominant: ER=1 ", sum(r["ER"] == 1 for r in dom), "GR=1 ", sum(r["GR"] == 1 for r in dom), "pc1 ", round(min(r["pc1_share"] for r in rows if r["dominant"]), 3), round(max(r["pc1_share"] for r in rows if r["dominant"]), 3))
# ( , A ): 1 ( 10 , , ), d
r3 = []
for f in sorted(glob.glob("results/confirm3/A_part*of*.jsonl")):
    r3 += [json.loads(l) for l in open(f) if l.strip()]
assert len(r3) == 120 and len({(r["d"], r["cell"], r["rep"]) for r in r3}) == 120
M3 = ["FUSE_new", "KG_new", "PLF", "ER", "GR", "ED", "BN"]
print("\n## round 3, group A, runs =", len(r3))
L.append(r"\multicolumn{9}{l}{\textit{$d=100$ and $d=200$, width $256\lceil d/100\rceil$, search bounded by $k_{\max}$}}\\")
for en, zh in GR + [("All designs", None)]:
    rs = [r for r in r3 if zh is None or group(r) == zh]
    h = {m: sum(r[m] == r["k"] for r in rs) for m in M3}
    print(f"  {en:30s} n={len(rs):3d} " + " ".join(f"{m}={h[m]}" for m in M3))
    L.append(f"\\quad {en} & {len(rs)} & " + " & ".join(str(h[m]) for m in M3) + r"\\")
if len(sys.argv) > 1:
    head = r"""\begin{tabular}{lrrrrrrrr}
\toprule
Design & Data sets & $\hat k_{\mathrm F}$ & $\hat k_{\mathrm G}$ & $\hat k_{\mathrm{CF}}$ & ER & GR & ED & $IC_{p2}$\\
\midrule
"""
    body = []
    for i, l in enumerate(L):
        if l.startswith(r"\multicolumn") and i > 0: body.append(r"\addlinespace")
        body.append(l)
    open(sys.argv[1], "w").write(head + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
