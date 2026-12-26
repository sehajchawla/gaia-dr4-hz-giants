"""Paper figures. Figures 1, 2, 4, 5 and 6 of the paper are vector PDFs in a Computer Modern serif that matches the text,
with black text and axes, closed frames, inward ticks on all four sides and no grid. The completeness map (paper Figure 3) uses
the same style.

File names predate the final figure order: fig1_validation (paper Fig. 1), fig2_hz_insolation (Fig. 2),
fig6_completeness (Fig. 3), fig3_moon_stability (Fig. 4), fig4_trojan_nbody (Fig. 5), fig5_distance_mass (Fig. 6).
"""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

import sys; sys.path.insert(0, 'scripts')
from hz_limits import seff   # Kopparapu et al. (2014), shared with analysis.py

# ---- common style for the paper figures
STYLE = {'font.family': 'serif', 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm', 'axes.unicode_minus': False,
         'axes.formatter.use_mathtext': True, 'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 8,
         'ytick.labelsize': 8, 'legend.fontsize': 7.5, 'text.color': 'black', 'axes.labelcolor': 'black',
         'axes.edgecolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'axes.linewidth': 0.6,
         'axes.spines.top': True, 'axes.spines.right': True, 'axes.grid': False,
         'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
         'xtick.minor.visible': True, 'ytick.minor.visible': True,
         'xtick.major.size': 3.5, 'ytick.major.size': 3.5, 'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8,
         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
         'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
         'legend.frameon': False, 'legend.handletextpad': 0.3, 'legend.borderaxespad': 0.3}
plt.rcParams.update(STYLE)

COL = 3.35          # one AASTeX column (in)
WIDE = 7.1          # full text width (in)
TIER = {'A_gold': ('#1f6fd1', 'D', 'Tier A'), 'B_strict': ('#f07a2c', 'o', 'Tier B'),
        'C_other': ('#14a37f', '^', 'Tier C'), 'D_flagged': ('#8e3fb0', 's', 'Tier D')}
ORDER = ['D_flagged', 'C_other', 'B_strict', 'A_gold']     # tier A drawn last, on top
ZT = {'D_flagged': 3, 'C_other': 4, 'B_strict': 5, 'A_gold': 6}
MS = 9              # marker area for the tier scatter plots
EDGE = dict(edgecolors='white', linewidths=0.35)

s = pd.read_csv('results/sample.csv'); h = pd.read_csv('results/hz_targets.csv')
pl = s[(s.p_planet > 0.5)]


def tier_scatter(ax, x, y, ms=MS, label=True):
    for k in ORDER:
        col, mk, lab = TIER[k]; m = h.reliability == k
        ax.scatter(x[m], y[m], s=ms, c=col, marker=mk, zorder=ZT[k], label=lab if label else None, **EDGE)


# ---- Fig. 2 of the paper: insolation vs Teff with the HZ
fig, ax = plt.subplots(figsize=(COL, 3.0))
t = np.linspace(2600, 7200, 200)
ax.fill_betweenx(t, seff('early_mars', t), seff('recent_venus', t), color='#dbe9fa', lw=0, label='Optimistic HZ', zorder=0)
ax.fill_betweenx(t, seff('max_greenhouse', t), seff('runaway_gh', t), color='#aecbef', lw=0, label='Conservative HZ', zorder=1)
ax.scatter(pl.S_avg, pl.teff_use, s=1.2, c='#cfcfcf', lw=0, zorder=2, label=r'All with $p_{\rm planet}>0.5$', rasterized=False)
tier_scatter(ax, h.S_avg, h.teff_use)
ax.set_xscale('log'); ax.set_xlim(20, 0.03); ax.set_ylim(2600, 7400)
ax.set_xlabel(r'Orbit-averaged insolation $\langle S\rangle$ ($S_\oplus$)'); ax.set_ylabel(r'Host $T_{\rm eff}$ (K)')
hd, lb = ax.get_legend_handles_labels()
l1 = ax.legend([hd[i] for i in (0, 1, 2)], [lb[i] for i in (0, 1, 2)], loc='lower center', bbox_to_anchor=(0.5, 1.075),
               ncol=3, columnspacing=0.9, fontsize=7, markerscale=2.5, borderaxespad=0.0, handlelength=1.4)
ax.add_artist(l1)
ax.legend([hd[i] for i in (6, 5, 4, 3)], [lb[i] for i in (6, 5, 4, 3)], loc='lower center', bbox_to_anchor=(0.5, 1.0),
          ncol=4, columnspacing=1.0, fontsize=7, markerscale=1.3, borderaxespad=0.0)
fig.savefig('figures/fig2_hz_insolation.pdf', bbox_extra_artists=[l1]); plt.close()

# ---- Fig. 4: moon stability limit vs eccentricity
fig, ax = plt.subplots(figsize=(COL, 2.75))
tier_scatter(ax, h.eccentricity, h.amax_moon_pro_rp)
ax.axhline(26.3, color='black', lw=0.7, ls=':', zorder=1)
ax.text(0.97, 26.3 * 1.07, 'Callisto', ha='right', va='bottom', fontsize=7.5, transform=ax.get_yaxis_transform())
ax.set_yscale('log'); ax.set_xlim(-0.02, 1.0)
ax.set_xlabel('Planet orbital eccentricity'); ax.set_ylabel(r'Prograde moon stability limit ($R_p$)')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.0, markerscale=1.3, borderaxespad=0.2)
fig.savefig('figures/fig3_moon_stability.pdf'); plt.close()

# ---- Fig. 5: Trojan survival vs eccentricity
fig, ax = plt.subplots(figsize=(COL, 2.75))
jit = np.random.default_rng(1).uniform(-0.012, 0.012, len(h))
tier_scatter(ax, h.eccentricity, h.trojan_nbody_frac + jit)
eb = [0, 0.1, 0.2, 0.3, 1.01]; mids = [0.05, 0.15, 0.25, 0.5]
means, sems = [], []
for a, b in zip(eb[:-1], eb[1:]):
    f = h.trojan_nbody_frac[(h.eccentricity >= a) & (h.eccentricity < b)]
    means.append(f.mean()); sems.append(f.std(ddof=1) / np.sqrt(len(f)))
ax.errorbar(mids, means, xerr=0.035, fmt='none', ecolor='black', elinewidth=2.2, capsize=0, zorder=8,
            label='Bin mean')
ax.errorbar(mids, means, yerr=sems, fmt='none', ecolor='black', elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=8)
ax.set_xlim(-0.02, 1.0); ax.set_ylim(-0.05, 1.05)
ax.set_xlabel('Planet orbital eccentricity'); ax.set_ylabel(r'$f_{\rm Troj}$')
ax.legend(loc='upper right', markerscale=1.3, labelspacing=0.25)
fig.savefig('figures/fig4_trojan_nbody.pdf'); plt.close()

# ---- Fig. 6: distance vs mass, with the ten highest-ranked tier A and B candidates numbered
fig, ax = plt.subplots(figsize=(COL, 2.9))
tier_scatter(ax, h.dist_pc, h.m2_mj, ms=7)
top = h[h.reliability.isin(['A_gold', 'B_strict'])].head(10)       # same order as the top-candidate table
ax.scatter(top.dist_pc, top.m2_mj, s=55, facecolors='none', edgecolors='black', linewidths=0.7, zorder=9)
ax.set_xscale('log'); ax.set_xlim(3, 1300); ax.set_ylim(0.3, 14.2)
# label positions: offsets in points, chosen per rank to keep labels clear of each other and of the densest points
OFF = {1: (-14, 8), 2: (6, 9), 3: (10, 7), 4: (-15, -6), 5: (13, 10), 6: (11, -8), 7: (-13, -9), 8: (-9, 13),
       9: (-15, 4), 10: (11, -9)}
for i, (_, r) in enumerate(top.iterrows(), start=1):
    dx, dy = OFF[i]
    ax.annotate(str(i), (r.dist_pc, r.m2_mj), xytext=(dx, dy), textcoords='offset points', fontsize=7.5,
                ha='center', va='center', zorder=10,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.85),
                arrowprops=dict(arrowstyle='-', lw=0.5, color='black', shrinkA=0, shrinkB=3.5))
ax.set_xlabel('Distance (pc)'); ax.set_ylabel(r'Planet mass ($M_{\rm J}$)')
ax.legend(loc='lower right', markerscale=1.4, labelspacing=0.25)
fig.savefig('figures/fig5_distance_mass.pdf'); plt.close()
print('ok')

# ---- Fig. 1: validation against literature orbits (one marker size in all panels)
v = pd.read_csv('results/validation_known.csv')
fig, axs = plt.subplots(1, 3, figsize=(WIDE, 2.25))
MV = 13
FILL = dict(s=MV, c='#1f6fd1', edgecolors='white', linewidths=0.4, zorder=3)
OPEN = dict(s=MV, facecolors='none', edgecolors='#f07a2c', linewidths=0.8, zorder=3)
u = pd.read_csv('results/validation_unconditional.csv'); um = u.pdiff < 0.1
ax = axs[0]; ax.scatter(u.pl_orbper[um], u.period[um], label='Within 10%', **FILL)
ax.scatter(u.pl_orbper[~um], u.period[~um], label=r'Differs by $>$10%', **OPEN)
lim = [u[['pl_orbper', 'period']].min().min() * 0.8, u[['pl_orbper', 'period']].max().max() * 1.2]
ax.plot(lim, lim, color='black', lw=0.7, zorder=1); ax.axhline(1400, color='black', lw=0.6, ls=':', zorder=1)
ax.legend(loc='lower right')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Literature period (d)'); ax.set_ylabel('DR4 period (d)')
ax = axs[1]; ax.scatter(v.pl_orbeccen, v.ecc_dr4, **FILL)
ax.plot([0, 1], [0, 1], color='black', lw=0.7, zorder=1); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xlabel('Literature eccentricity'); ax.set_ylabel('DR4 eccentricity')
ax = axs[2]; tm = v.pl_bmassprov == 'Mass'
ax.scatter(v.pl_bmassj[tm], v.m2_mj[tm], label='True mass', **FILL)
ax.scatter(v.pl_bmassj[~tm], v.m2_mj[~tm], label=r'$M\sin i$', **OPEN)
lim = [0.3, 30]; ax.plot(lim, lim, color='black', lw=0.7, zorder=1)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel(r'Literature mass ($M_{\rm J}$)'); ax.set_ylabel(r'DR4 mass ($M_{\rm J}$)'); ax.legend(loc='lower right')
for a, l in zip(axs, 'abc'): a.text(0.05, 0.95, f'({l})', transform=a.transAxes, va='top', ha='left')
fig.tight_layout(w_pad=1.5); fig.savefig('figures/fig1_validation.pdf'); plt.close()

# ---- Fig. 3 of the paper: completeness map (same font, sizes and frame as the other figures)
g = pd.read_csv('results/completeness_grid.csv'); dt = pd.read_csv('results/occurrence_detections.csv')
P_ = np.sort(g.period.unique()); M_ = np.sort(g['mass'].unique())
Z = g.pivot(index='mass', columns='period', values='C').loc[M_, P_].values
fig, ax = plt.subplots(figsize=(COL, 2.75))
cs = ax.contourf(P_, M_, Z, levels=[0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], cmap='Blues', vmin=-0.15, vmax=1.0)
cl = ax.contour(P_, M_, Z, levels=[0.1, 0.5, 0.9], colors='#555555', linewidths=0.5)
ax.clabel(cl, fmt='%.1f', fontsize=7, manual=[(200, 2.2), (1150, 1.75), (545, 16.5)])   # clear of the detections
ax.scatter(dt.period, dt.m2_mj, s=MS, c='#f07a2c', zorder=3, label='Counted detections', **EDGE)
for x_ in (400, 800): ax.axvline(x_, color='black', lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(P_[0], P_[-1]); ax.set_ylim(M_[0], M_[-1])
ax.set_xlabel('Orbital period (d)'); ax.set_ylabel(r'Companion mass ($M_{\rm J}$)')
cb = fig.colorbar(cs, ax=ax, pad=0.02); cb.set_label('Mean completeness')
cb.ax.tick_params(direction='in', which='both'); cb.outline.set_linewidth(0.6); cb.ax.minorticks_off()
ax.legend(frameon=True, framealpha=0.9, edgecolor='none', loc='lower right', markerscale=1.3)
fig.savefig('figures/fig6_completeness.pdf'); plt.close()
print('ok6')
