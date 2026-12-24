import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

import sys; sys.path.insert(0, 'scripts')
from hz_limits import seff   # Kopparapu et al. (2014), shared with analysis.py
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
TIER = {'A_gold':('#257de0','Tier A (gold)'),'B_strict':('#f47230','Tier B (strict or $p_{\\rm dark}>0.5$)'),'C_other':('#00b894','Tier C'),'D_flagged':('#8a8a8a','Tier D (flagged)')}
MK={'A_gold':'D','B_strict':'o','C_other':'^','D_flagged':'s'}
ORDER=['D_flagged','C_other','B_strict','A_gold']
plt.rcParams.update({'font.size':8,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,'axes.edgecolor':TXT2,'axes.labelcolor':TXT,'xtick.color':TXT2,'ytick.color':TXT2,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.6,'axes.axisbelow':True})
s=pd.read_csv('results/sample.csv'); h=pd.read_csv('results/hz_targets.csv')
pl=s[(s.p_planet>0.5)]
# Fig 1: insolation vs Teff with HZ
fig,ax=plt.subplots(figsize=(3.4,3.0),dpi=300)
t=np.linspace(2600,7200,200)
ax.fill_betweenx(t,seff('early_mars',t),seff('recent_venus',t),color='#dbe9fa',lw=0,label='Optimistic HZ')
ax.fill_betweenx(t,seff('max_greenhouse',t),seff('runaway_gh',t),color='#b7d3f4',lw=0,label='Conservative HZ')
ax.scatter(pl.S_avg,pl.teff_use,s=3,c='#b3b3b3',lw=0,label=f'All with $p_{{\\rm planet}}>0.5$ (N={len(pl)})')
for k in ORDER:
    col,lab=TIER[k]; x=h[h.reliability==k]; ax.scatter(x.S_avg,x.teff_use,s=8,c=col,marker=MK[k],edgecolors='white',linewidths=0.3,label=f'{lab.split(" (")[0]} (N={len(x)})')
ax.set_xscale('log'); ax.set_xlim(20,0.03); ax.set_ylim(2600,7400)
ax.set_xlabel(r'Orbit-averaged insolation $\langle S\rangle$ [$S_\oplus$]'); ax.set_ylabel(r'Host $T_{\rm eff}$ [K]')
ax.legend(frameon=True,framealpha=0.92,edgecolor='none',loc='lower left',handletextpad=0.2,borderaxespad=0.2,labelspacing=0.3,fontsize=5.8); fig.tight_layout(); fig.savefig('figures/fig2_hz_insolation.png'); plt.close()
# Fig 2: moon stability region vs eccentricity
fig,ax=plt.subplots(figsize=(3.4,2.8),dpi=300)
for k in ORDER:
    col,lab=TIER[k]; x=h[h.reliability==k]; ax.scatter(x.eccentricity,x.amax_moon_pro_rp,s=8,c=col,marker=MK[k],edgecolors='white',linewidths=0.3,label=lab.split(' (')[0])
ax.axhline(26.3,color=TXT2,lw=1,ls=':'); ax.text(0.62,28,"Callisto's orbit (26 $R_{\\rm J}$)",color=TXT2,fontsize=6.5)
ax.set_yscale('log'); ax.set_xlabel('Planet orbital eccentricity'); ax.set_ylabel('Prograde moon stability limit [$R_p$]')
ax.legend(frameon=False,loc='lower left',ncol=2,handletextpad=0.2,columnspacing=0.8); fig.tight_layout(); fig.savefig('figures/fig3_moon_stability.png'); plt.close()
# Fig 3: Trojan survival vs eccentricity
fig,ax=plt.subplots(figsize=(3.4,2.6),dpi=300)
for k in ORDER:
    col,lab=TIER[k]; x=h[h.reliability==k]; ax.scatter(x.eccentricity,x.trojan_nbody_frac+np.random.default_rng(1).uniform(-0.012,0.012,len(x)),s=8,c=col,marker=MK[k],edgecolors='white',linewidths=0.3,label=lab.split(' (')[0])
eb=[0,0.1,0.2,0.3,1.01]; mids=[0.05,0.15,0.25,0.5]
means=[h.trojan_nbody_frac[(h.eccentricity>=a)&(h.eccentricity<b)].mean() for a,b in zip(eb[:-1],eb[1:])]
ax.plot(mids,means,'k_',ms=14,mew=1.6,label='Bin mean',zorder=4)
ax.set_xlabel('Planet orbital eccentricity'); ax.set_ylabel('$f_{\\rm Troj}$ (fraction of $L_4$/$L_5$ particles\nsurviving $10^4$ orbits)')
ax.legend(frameon=False,loc='upper right',handletextpad=0.2); fig.tight_layout(); fig.savefig('figures/fig4_trojan_nbody.png'); plt.close()
# Fig 4: distance vs planet mass, HZ sample
fig,ax=plt.subplots(figsize=(3.4,2.8),dpi=300)
for k in ORDER:
    col,lab=TIER[k]; x=h[h.reliability==k]; ax.scatter(x.dist_pc,x.m2_mj,s=8,c=col,marker=MK[k],edgecolors='white',linewidths=0.3,label=lab.split(' (')[0])
top=h[h.reliability.isin(['A_gold','B_strict'])].head(10)  # same order as Table 2
for i,(_,r) in enumerate(top.iterrows()): ax.annotate(str(i+1),(r.dist_pc,r.m2_mj),xytext=(2,2),textcoords='offset points',fontsize=6,color=TXT)
ax.set_xscale('log'); ax.set_xlabel('Distance [pc]'); ax.set_ylabel('Planet mass [$M_{\\rm J}$]')
ax.legend(frameon=False,loc='lower right',handletextpad=0.2); fig.tight_layout(); fig.savefig('figures/fig5_distance_mass.png'); plt.close()
print('ok')
# Fig 5: validation against literature orbits
v=pd.read_csv('results/validation_known.csv')
fig,axs=plt.subplots(1,3,figsize=(7.1,2.4),dpi=300)
# panel (a): every DR4 solution with p_planet > 0.5 on an archive host, against its closest known planet below 13 MJ
u=pd.read_csv('results/validation_unconditional.csv'); um=u.pdiff<0.1
ax=axs[0]; ax.scatter(u.pl_orbper[um],u.period[um],s=12,c='#257de0',edgecolors='white',linewidths=0.5,label='Within 10%')
ax.scatter(u.pl_orbper[~um],u.period[~um],s=14,facecolors='none',edgecolors='#f47230',linewidths=0.8,label='Differs by $>$10%')
lim=[u[['pl_orbper','period']].min().min()*0.8,u[['pl_orbper','period']].max().max()*1.2]; ax.plot(lim,lim,color=TXT2,lw=1)
ax.axhline(1400,color=TXT2,lw=0.8,ls=':'); ax.legend(frameon=False,fontsize=6,loc='lower right')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel('Literature period [d]'); ax.set_ylabel('DR4 period [d]')
ax=axs[1]; ax.scatter(v.pl_orbeccen,v.ecc_dr4,s=12,c='#257de0',edgecolors='white',linewidths=0.5)
ax.plot([0,1],[0,1],color=TXT2,lw=1); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_xlabel('Literature eccentricity'); ax.set_ylabel('DR4 eccentricity')
ax=axs[2]; tm=v.pl_bmassprov=='Mass'
ax.scatter(v.pl_bmassj[tm],v.m2_mj[tm],s=12,c='#257de0',edgecolors='white',linewidths=0.5,label='True mass')
ax.scatter(v.pl_bmassj[~tm],v.m2_mj[~tm],s=14,facecolors='none',edgecolors='#f47230',linewidths=0.8,label=r'$M\sin i$')
lim=[0.3,30]; ax.plot(lim,lim,color=TXT2,lw=1); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Literature mass [$M_{\\rm J}$]'); ax.set_ylabel('DR4 mass [$M_{\\rm J}$]'); ax.legend(frameon=False,fontsize=6.5,loc='upper left')
for a,l in zip(axs,'abc'): a.text(0.04,0.96,f'({l})',transform=a.transAxes,va='top',fontsize=8,weight='bold')
ax.legend(frameon=False,loc='lower right')
fig.tight_layout(); fig.savefig('figures/fig1_validation.png'); plt.close()

# Fig 6: detection model in the mass-period plane (mean completeness over the parent sample) with the counted detections
import json as _json
g=pd.read_csv('results/completeness_grid.csv'); dt=pd.read_csv('results/occurrence_detections.csv')
P_=np.sort(g.period.unique()); M_=np.sort(g['mass'].unique())
Z=g.pivot(index='mass',columns='period',values='C').loc[M_,P_].values
fig,ax=plt.subplots(figsize=(3.4,2.8),dpi=300)
cs=ax.contourf(P_,M_,Z,levels=[0,0.05,0.1,0.25,0.5,0.75,0.9,1.0],cmap='Blues',vmin=-0.15,vmax=1.0)
cl=ax.contour(P_,M_,Z,levels=[0.1,0.5,0.9],colors=TXT2,linewidths=0.5)
ax.clabel(cl,fmt='%.1f',fontsize=5.5)
ax.scatter(dt.period,dt.m2_mj,s=9,c='#f47230',edgecolors='white',linewidths=0.4,zorder=3,label=f'Counted detections (N={len(dt)})')
for x_ in (400,800): ax.axvline(x_,color=TXT,lw=0.6,ls=':')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(P_[0],P_[-1]); ax.set_ylim(M_[0],M_[-1]); ax.grid(False)
ax.set_xlabel('Orbital period (d)'); ax.set_ylabel(r'Companion mass ($M_{\rm J}$)')
cb=fig.colorbar(cs,ax=ax,pad=0.02); cb.set_label('Mean completeness',fontsize=7); cb.ax.tick_params(labelsize=6)
ax.legend(frameon=True,framealpha=0.9,edgecolor='none',loc='lower right',handletextpad=0.2)
fig.tight_layout(); fig.savefig('figures/fig6_completeness.png'); plt.close()
print('ok6')
