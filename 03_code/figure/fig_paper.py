"""18 ( ). results/ duet json. 
 1: , ( ). 2: 222 . 3: ."""
import sys, json, numpy as np
from style import *
plt.rcParams.update({'font.family': 'Liberation Sans'})
DUET = sys.argv[1]
E = load('emp_spectral.json'); R = load('replicate_spectral.json')
METH = [('FUSE', 'Fused estimator'), ('KG', 'Jacobian gap'), ('PLF', 'Closed form'), ('ER', 'Eigenvalue ratio'), ('GR', 'Growth ratio'), ('ED', 'Edge distribution'), ('BN', 'Bai–Ng')]
for r in R: r['KG'] = r['G2'] if r['G2'] < 25 else r['G1']

# ---------- 1 ----------
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw=dict(wspace=0.42, left=0.07, right=0.99, bottom=0.2, top=0.86))
ev = np.array(E['25']['top_eigs']); j = np.arange(1, 11)
ax[0].bar(j, ev, color=[C['grey']] * 10, width=0.7); ax[0].set_yscale('log'); ax[0].set_xticks(j)
ax[0].set_xlabel('Rank of eigenvalue'); ax[0].set_ylabel('Eigenvalue of sample covariance'); ax[0].set_title('25 portfolios, raw', fontsize=7.5)
ax[0].annotate('first eigenvalue: 87% of variance;\nthe eigenvalue ratio picks 1', xy=(1.4, ev[0] * 0.55), xytext=(3.2, 5), fontsize=6.5, color=C['ink'], arrowprops=dict(arrowstyle='-', lw=0.5, color=C['grey']))
for a, key, ttl in [(ax[1], '25', '25 portfolios, transformed'), (ax[2], '100', '98 portfolios, transformed')]:
    for s, col, mk in [('0.16', C['light'], 's'), ('0.3', C['deep'], 'o'), ('0.44', C['rose'], '^')]:
        mu = np.array(E[key]['transformed_spectrum'][s]); a.plot(np.arange(1, 13), mu, marker=mk, ms=3, lw=0.9, color=col, label='σ = %s' % ('0.30' if s == '0.3' else s))
    a.axvspan(3, 4, color=C['pale'], alpha=0.6, lw=0); a.set_xticks(range(1, 13, 1)); a.set_ylim(0, 1.05)
    a.set_xlabel('Rank of eigenvalue'); a.set_ylabel('λ / (λ + σ²)'); a.set_title(ttl, fontsize=7.5); a.text(3.5, 0.06, 'largest gap', fontsize=6.5, ha='center', color=C['deep'])
ax[1].legend(fontsize=6.5, loc='upper right')
for a, s in zip(ax, 'abc'): tag(a, s, dx=-0.2)
save(fig, 'fig1_intro')

# ---------- 2 ----------
def grp(r):
    lin = r['kind'] == 'linear'
    if r['noise'] == 'het': return 'Linear, heteroskedastic noise'
    if r['noise'] == 't3': return 'Nonlinear, heavy-tailed noise'
    if lin: return 'Linear, dominant factor' if r['dominant'] else 'Linear, similar strength'
    if r['dominant']: return 'Nonlinear, dominant factor'
    return 'Nonlinear, similar strength, k ≤ 3' if r['k'] <= 3 else 'Nonlinear, similar strength, k ≥ 5'
ORDER = ['Linear, similar strength', 'Linear, dominant factor', 'Linear, heteroskedastic noise', 'Nonlinear, similar strength, k ≤ 3', 'Nonlinear, similar strength, k ≥ 5', 'Nonlinear, dominant factor', 'Nonlinear, heavy-tailed noise']
tab = {}
for g in ORDER:
    rows = [r for r in R if grp(r) == g]; tab[g] = (len(rows), [sum(r[m] == r['k'] for r in rows) for m, _ in METH])
tot = [sum(r[m] == r['k'] for r in R) for m, _ in METH]
fig = plt.figure(figsize=(7.2, 3.3)); gs = fig.add_gridspec(1, 2, width_ratios=[1.9, 1], wspace=0.5, left=0.3, right=0.985, bottom=0.12, top=0.8)
a = fig.add_subplot(gs[0]); M = np.array([[h / tab[g][0] for h in tab[g][1]] for g in ORDER] + [[t / len(R) for t in tot]])
a.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
labs = ['%s (%d)' % (g, tab[g][0]) for g in ORDER] + ['All designs (%d)' % len(R)]
a.set_yticks(range(len(labs))); a.set_yticklabels(labs); a.set_xticks(range(len(METH))); a.set_xticklabels([n for _, n in METH], rotation=30, ha='left'); a.xaxis.tick_top()
for i in range(M.shape[0]):
    for jx in range(M.shape[1]):
        cnt = (tab[ORDER[i]][1][jx] if i < len(ORDER) else tot[jx])
        a.text(jx, i, str(cnt), ha='center', va='center', fontsize=7, color='white' if M[i, jx] > 0.6 else C['ink'], fontweight='bold' if jx == 0 else 'normal')
a.axhline(len(ORDER) - 0.5, color=C['ink'], lw=0.6); a.tick_params(length=0)
for sp in a.spines.values(): sp.set_visible(False)
tag(a, 'a', dx=-0.7, dy=1.2)
b = fig.add_subplot(gs[1]); y = np.arange(len(METH))[::-1]
under = [sum(r[m] < r['k'] for r in R) for m, _ in METH]; over = [sum(r[m] > r['k'] for r in R) for m, _ in METH]
b.barh(y, [-u for u in under], color=C['rose'], height=0.62, label='Underestimates'); b.barh(y, over, color=C['sage'], height=0.62, label='Overestimates')
for yy, u, o in zip(y, under, over):
    if u: b.text(-u - 2, yy, str(u), ha='right', va='center', fontsize=6.5)
    if o: b.text(o + 2, yy, str(o), ha='left', va='center', fontsize=6.5)
    if not u and not o: b.text(2, yy, '0', ha='left', va='center', fontsize=6.5)
b.axvline(0, color=C['ink'], lw=0.6); b.set_yticks(y); b.set_yticklabels([n for _, n in METH]); b.set_xlim(-45, 115); b.set_xlabel('Number of data sets (of 222)'); b.legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, 1.16), ncol=2, columnspacing=1.0, handlelength=1.2)
b.spines['left'].set_visible(False); b.tick_params(axis='y', length=0)
tag(b, 'b', dx=-0.85, dy=0.98)
save(fig, 'fig2_simulation')
json.dump(dict(order=ORDER, methods=[m for m, _ in METH], table={g: dict(n=tab[g][0], hits=tab[g][1]) for g in ORDER}, total=tot, under=under, over=over),
          open(os.path.join(OUT, 'fig2_data_en.json'), 'w'), ensure_ascii=False, indent=1)

# ---------- 3 ----------
OOS = json.load(open(DUET + '/empirical/emp_i42_oos.json')); CMP = json.load(open(DUET + '/empirical/emp_i42_competitors.json'))
B = {k: json.load(open(DUET + '/empirical/emp_i42_boot_fuse_%s .json' % k)) for k in ['25', '100']}
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(wspace=0.45, left=0.2, right=0.99, bottom=0.2, top=0.88, width_ratios=[1.15, 1, 1]))
names = ['Fused estimator', 'Closed form, medium grid', 'Edge distribution', 'Eigenvalue ratio', 'Growth ratio', 'Bai–Ng', '90% of variance', 'ML intrinsic dimension', 'Two-NN intrinsic dimension']
vals = {k: [B[k]['original']['FUSE'], E[k]['PL1'], E[k]['ED'], E[k]['ER'], E[k]['GR'], CMP[k + ' ']['BN'], CMP[k + ' ']['P90'], CMP[k + ' ']['LB'], CMP[k + ' ']['TN']] for k in ['25', '100']}
y = np.arange(len(names))[::-1]
ax[0].axvline(3, color=C['pale'], lw=6, zorder=0)
ax[0].scatter(vals['25'], y + 0.13, s=16, color=[C['deep']] + [C['grey']] * 8, marker='o', label='25 portfolios', zorder=3)
ax[0].scatter(vals['100'], y - 0.13, s=16, facecolor='white', edgecolor=[C['deep']] + [C['grey']] * 8, marker='o', lw=0.9, label='98 portfolios', zorder=3)
ax[0].set_xscale('log'); ax[0].set_xticks([1, 3, 10, 30]); ax[0].set_xticklabels(['1', '3', '10', '30']); ax[0].set_yticks(y); ax[0].set_yticklabels(names); ax[0].set_xlabel('Estimated number of factors'); ax[0].legend(fontsize=6.5, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, handletextpad=0.2)
for a, key, ttl in [(ax[1], '25port', '25 portfolios'), (ax[2], '100port', '98 portfolios')]:
    ks = range(1, 8); rms = [OOS[key]['models']['PCA%d' % k]['rms_alpha_ann'] for k in ks]
    a.plot(ks, rms, marker='o', ms=3.5, lw=1.1, color=C['deep']); a.axvline(3, color=C['pale'], lw=6, zorder=0)
    a.axhline(OOS[key]['models']['FF3']['rms_alpha_ann'], color=C['rose'], lw=0.8, ls='--'); a.text(7, OOS[key]['models']['FF3']['rms_alpha_ann'], 'Fama–French three factors', fontsize=6, color=C['rose'], ha='right', va='bottom')
    a.set_xticks(list(ks)); a.set_xlabel('Principal components'); a.set_ylabel('Pricing error (% per year)'); a.set_title(ttl, fontsize=7.5)
for a, s, dx in zip(ax, 'abc', [-0.75, -0.32, -0.32]): tag(a, s, dx=dx)
save(fig, 'fig3_empirical')
