"""3(2026-12-22). 03_code/figure/fig_paper.py 3 , , ; , , style.py. 
 : 
 1. json ; 
 2. results/fix_2026-12-22; 
 3. Fama–French three factors , . , . 
 : python make_fig3.py <duet_litmap > < json> < > [orig]
 orig ; duet json, 3, ( , 0 )."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); FIG = os.path.join(HERE, "..", "figure"); sys.path.insert(0, FIG)
import style
OOS_FILE, style.OUT = sys.argv[2], sys.argv[3]
src = open(os.path.join(FIG, "fig_paper.py"), encoding="utf-8").read()
head = src[:src.index("# ---------- 1 ----------")]; body = src[src.index("# ---------- 3 ----------"):]
def swap(s, old, new): assert s.count(old) == 1, old; return s.replace(old, new)
body = swap(body, "open(DUET + '/empirical/emp_i42_oos.json')", "open(OOS_FILE)")
if len(sys.argv) < 5:
    body = swap(body, "a.text(7, ", "a.text(0.85, "); body = swap(body, "'Fama–French three factors', fontsize=6, color=C['rose'], ha='right', va='bottom'", "'Fama–French\\nthree factors', fontsize=6, color=C['rose'], ha='left', va='top', linespacing=1.05")
exec(compile(head + body, "fig_paper_fig3", "exec"))
