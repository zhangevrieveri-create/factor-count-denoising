"""(2026-12-22): emp_i42_oos.py emp_i42.py , , json . 
 : python regress_oos_asis.py <duet_litmap > < >
 : < >/emp_i42_oos_asis_rerun.json . ."""
import sys, os, io, json, tempfile, shutil
DU, OUT = sys.argv[1], sys.argv[2]
src = open(DU + "/empirical/emp_i42_oos.py", encoding="utf-8").read()
old = 'open(_os.path.join(_HERE, "emp_i42.py"))'; assert src.count(old) == 1
src = src.replace(old, 'open(%r)' % (DU + "/empirical/emp_i42.py"))
tmp = tempfile.mkdtemp(); sys.argv = ["x", tmp, DU + "/data"]
exec(compile(src, "emp_i42_oos_asis", "exec"), {"__name__": "__main__"})
new = json.load(open(tmp + "/emp_i42_oos.json")); shutil.move(tmp + "/emp_i42_oos.json", OUT + "/emp_i42_oos_asis_rerun.json"); shutil.rmtree(tmp)
ref = json.load(open(DU + "/empirical/emp_i42_oos.json"))
print("\n json ( )")
for w in ref:
    for k in ("N", "T_oos", "n_windows"): assert ref[w][k] == new[w][k]
    for m in ref[w]["models"]:
        a, b = ref[w]["models"][m], new[w]["models"][m]; assert a.keys() == b.keys()
        print(w, m, " ".join("%s=%.1e" % (q, abs(a[q] - b[q])) for q in a))
