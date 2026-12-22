"""(02_plan/ _ _2026-12-21.md): 1 . 
 duet ( , ) results/recheck/{val,emp}.jsonl, results/recheck_summary.json. 
 : python recheck_summary.py"""
import json, os
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
DUET = os.path.normpath(os.path.join(HERE, "..", "..", "first_round", "first_round", "duet_litmap"))
KMAX = 10
out = {}


def mode_low(v):
    c = Counter(v); top = max(c.values()); return int(min(q for q, n in c.items() if n == top))


def cls(est, k):
    return "ok" if est == k else ("under" if est < k else "over")


# ---- (a) 192 : ----
tot = 0; same = 0; tie = 0; bounded = 0; fuse_ok_old = 0; fuse_ok_new = 0; g_old = Counter(); g_new = Counter()
for f in ("i42_full.json", "i42_strength.json"):
    for cell in json.load(open(os.path.join(DUET, "simulation", "I4-2", f))):
        k = cell["k"]
        for r in cell["reps"]:
            tot += 1
            g2 = r["G2_by_sigma"]; old_g = r["G2"] if r["G2"] < 25 else r["G1"]; e = r["ER"]
            fuse_ok_old += int(max(old_g, e) == k); g_old[cls(old_g, k)] += 1
            if max(g2) <= KMAX:
                new_g = mode_low(g2)
                same += int(new_g == old_g); tie += int(new_g != old_g)
                fuse_ok_new += int(max(new_g, e) == k); g_new[cls(new_g, k)] += 1
            else:
                # KMAX KMAX u; u,
                unknown = [i for i, v in enumerate(g2) if v > KMAX]
                poss_g = set(); poss_f = set()
                import itertools
                for us in itertools.product(range(1, KMAX + 1), repeat=len(unknown)):
                    v = list(g2)
                    for i, u in zip(unknown, us): v[i] = u
                    ng = mode_low(v); poss_g.add(cls(ng, k)); poss_f.add(max(ng, e) == k)
                assert poss_f == {True}, ("fused not determined", f, k, g2, e)
                assert len(poss_g) == 1, ("gap class not determined", f, k, g2)
                bounded += 1; fuse_ok_new += 1; g_new[poss_g.pop()] += 1
out["sim192"] = dict(n=tot, same_gap=same, tie_changed_gap=tie, has_level_above_kmax=bounded,
                     fused_correct_old=fuse_ok_old, fused_correct_new=fuse_ok_new, gap_old=dict(g_old), gap_new=dict(g_new))
print(" :", out["sim192"])

# ---- (b) 30 : ----
pv = os.path.join(HERE, "results", "recheck", "val.jsonl")
if os.path.exists(pv):
    V = [json.loads(l) for l in open(pv) if l.strip()]
    out["val"] = dict(n=len(V), match_duet=sum(r["match_duet"] for r in V),
                      fused_correct_old=sum(r["FUSE_old"] == r["k"] for r in V), fused_correct_new=sum(r["FUSE_new"] == r["k"] for r in V),
                      fused_same=sum(r["FUSE_old"] == r["FUSE_new"] for r in V),
                      gap_old=dict(Counter(cls(r["KG_old"], r["k"]) for r in V)), gap_new=dict(Counter(cls(r["KG_new"], r["k"]) for r in V)),
                      gap_changed=[dict(cell=r["cell"], rep=r["rep"], k=r["k"], kind=r["kind"], noise=r["noise"], dominant=r["dominant"],
                                        G2=r["G2_by_sigma"], G2cap=r["G2cap_by_sigma"], G1=r["G1_by_sigma"], KG_old=r["KG_old"], KG_new=r["KG_new"], ER=r["ER"])
                                   for r in V if r["KG_old"] != r["KG_new"]],
                      het=[dict(G2=r["G2_by_sigma"], G2cap=r["G2cap_by_sigma"], KG_new=r["KG_new"]) for r in V if r["noise"] == "het"])
    print(" :", {q: out["val"][q] for q in ("n", "match_duet", "fused_correct_old", "fused_correct_new", "fused_same", "gap_old", "gap_new")})
    for g in out["val"]["gap_changed"]: print(" :", g)
    print(" heteroskedastic :", out["val"]["het"])
    if len(V) == 30:
        go = Counter(out["sim192"]["gap_old"]) + Counter(out["val"]["gap_old"]); gn = Counter(out["sim192"]["gap_new"]) + Counter(out["val"]["gap_new"])
        out["sim222"] = dict(fused_correct_old=out["sim192"]["fused_correct_old"] + out["val"]["fused_correct_old"],
                             fused_correct_new=out["sim192"]["fused_correct_new"] + out["val"]["fused_correct_new"], gap_old=dict(go), gap_new=dict(gn))
        print("Total 222:", out["sim222"])
        # 4.2 : nonlinear dominant 25 , nonlinear ( ), linear dominant
        nd = [r for r in V if r["kind"] == "nonlinear" and r["dominant"]]
        ld = [r for r in V if r["kind"] == "linear" and r["dominant"]]
        out["val_slices"] = dict(nonlinear_dominant=dict(n=len(nd), gap_new_ok=sum(r["KG_new"] == r["k"] for r in nd), gap_old_ok=sum(r["KG_old"] == r["k"] for r in nd)),
                                 linear_dominant=dict(n=len(ld), gap_new_ok=sum(r["KG_new"] == r["k"] for r in ld), gap_old_ok=sum(r["KG_old"] == r["k"] for r in ld)))
        print(" :", out["val_slices"])

# ---- (c) ----
pe = os.path.join(HERE, "results", "recheck", "emp.jsonl")
E = {json.loads(l)["which"]: json.loads(l) for l in open(pe) if l.strip()} if os.path.exists(pe) else {}
for w, tag in (("25port", "p25"), ("100port", "p98")):
    j = json.load(open(os.path.join(DUET, "empirical", f"emp_i42_boot_fuse_{w}.json")))
    oldf = Counter(b["FUSE"] for b in j["boots"]); newf = Counter(); src = Counter()
    for i, b in enumerate(j["boots"]):
        if max(b["gaps2"]) <= KMAX:
            newf[max(mode_low(b["gaps2"]), b["ER"])] += 1; src["stored"] += 1
        else:
            unknown = [q for q, v in enumerate(b["gaps2"]) if v > KMAX]
            poss = set()
            import itertools
            for us in itertools.product(range(1, KMAX + 1), repeat=len(unknown)):
                v = list(b["gaps2"])
                for q, u in zip(unknown, us): v[q] = u
                poss.add(max(mode_low(v), b["ER"]))
            if len(poss) == 1:
                newf[poss.pop()] += 1; src["implied"] += 1
            elif tag == "p98" and f"boot{i}" in E:
                assert E[f"boot{i}"]["match_duet"]; newf[E[f"boot{i}"]["FUSE_new"]] += 1; src["retrained"] += 1
            else:
                newf["undetermined"] += 1
    o = j["original"]
    if max(o["gaps2"]) <= KMAX: full_new = max(mode_low(o["gaps2"]), o["ER"])
    else:
        assert tag == "p98" and E["original"]["match_duet"]; full_new = E["original"]["FUSE_new"]
    out["emp_" + tag] = dict(full_old=o["FUSE"], full_new=full_new, full_small_grid_all_positions=o["gaps2"],
                             full_small_grid_first_kmax=(E["original"]["G2cap_by_sigma"] if tag == "p98" and "original" in E else o["gaps2"]),
                             boot_old={str(k): v for k, v in oldf.items()}, boot_new={str(k): v for k, v in newf.items()}, boot_source=dict(src))
    print(" ", w, out["emp_" + tag])
if "boot20" in E:
    out["emp_check_boot20"] = dict(match_duet=E["boot20"]["match_duet"], FUSE_old=E["boot20"]["FUSE_old"], FUSE_new=E["boot20"]["FUSE_new"])
    print(" 20 :", out["emp_check_boot20"])
json.dump(out, open(os.path.join(HERE, "results", "recheck_summary.json"), "w"), ensure_ascii=False, indent=1)
