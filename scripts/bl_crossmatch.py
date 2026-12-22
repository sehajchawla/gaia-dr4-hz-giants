"""Cross-match HZ giant-planet hosts with Breakthrough Listen catalogues.
Wlodarczyk-Sroka et al. 2020 (MNRAS 498, 5720; Gaia DR2 stars in BL primary-beam fields, with min detectable EIRP)
Isaacson et al. 2017 (PASP 129, 054501; BL nearby-star target list)."""
import numpy as np, pandas as pd, io
def read_viz(p):
    lines=[l for l in open(p) if not l.startswith('#') and l.strip()]
    df=pd.read_csv(io.StringIO(''.join([lines[0]]+lines[3:])), sep='\t')
    df.columns=[c.strip() for c in df.columns]; return df
hz=pd.read_csv('results/hz_targets.csv').drop(columns=['pmra','pmdec','bl_target','bl_instrument','bl_offset_arcmin','bl_min_eirp_W','bl_sep_arcsec','bl_primary_target','isaacson2017'],errors='ignore')
g=pd.read_csv('data/gsource.csv')[['source_id','pmra','pmdec']]
# gaia_source lacks proper motions for some NSS sources (DR4 known issue); fall back to the orbit-solution values
ob=pd.read_csv('data/orbits.csv')[['source_id','pmra_orb','pmdec_orb']].drop_duplicates('source_id')
hz=hz.merge(g,on='source_id',how='left').merge(ob,on='source_id',how='left')
hz['pmra']=hz.pmra.fillna(hz.pmra_orb); hz['pmdec']=hz.pmdec.fillna(hz.pmdec_orb); hz=hz.drop(columns=['pmra_orb','pmdec_orb'])
DR4_EPOCH=2017.5  # Gaia DR4 reference epoch (J2017.5)
def sep(ra1,de1,ra2,de2):
    r1,d1,r2,d2=map(np.radians,(ra1,de1,ra2,de2))
    return np.degrees(np.arccos(np.clip(np.sin(d1)*np.sin(d2)+np.cos(d1)*np.cos(d2)*np.cos(r1-r2),-1,1)))*3600
def propagate(df, epoch):
    dt=epoch-DR4_EPOCH
    return (df.ra + df.pmra.fillna(0)*dt/3.6e6/np.cos(np.radians(df.dec)), df.dec + df.pmdec.fillna(0)*dt/3.6e6)
w=read_viz('data/bl_wlodarczyk2020.tsv')
for c in ['RA_ICRS','DE_ICRS','min-detec-EIRP','Offset-arcmin']: w[c]=pd.to_numeric(w[c],errors='coerce')
ra15,de15=propagate(hz,2015.5)
rows=[]
for i,(r,dd) in enumerate(zip(ra15,de15)):
    near=w[(abs(w.DE_ICRS-dd)<0.002)]
    if len(near)==0: continue
    s=sep(r,dd,near.RA_ICRS.values,near.DE_ICRS.values); k=s.argmin()
    if s[k]<2.0:
        n=near.iloc[k]; rows.append(dict(source_id=hz.source_id.iloc[i], bl_target=str(n.Target).strip(), bl_instrument=str(n.InstT).strip(),
            bl_offset_arcmin=n['Offset-arcmin'], bl_min_eirp_W=n['min-detec-EIRP'], bl_sep_arcsec=s[k], bl_primary_target=str(n['Price-target?']).strip().lower()))
wm=pd.DataFrame(rows).sort_values('bl_min_eirp_W').drop_duplicates('source_id') if rows else pd.DataFrame(columns=['source_id'])
iz=read_viz('data/bl_isaacson2017.tsv')
from astropy.coordinates import SkyCoord; import astropy.units as u
cI=SkyCoord(iz.RAJ2000.str.strip(), iz.DEJ2000.str.strip(), unit=(u.hourangle,u.deg))
ra00,de00=propagate(hz,2000.0)
cH=SkyCoord(ra00.values*u.deg, de00.values*u.deg)
idx,d2d,_=cH.match_to_catalog_sky(cI)
hz['isaacson2017']=np.where(d2d.arcsec<20, iz.Star.str.strip().values[idx], '')
out=hz.merge(wm,on='source_id',how='left')
out.to_csv('results/hz_targets.csv',index=False)
print('HZ hosts:',len(hz),'| in BL fields (Wlodarczyk-Sroka 2020):',out.bl_target.notna().sum(),
      '| as BL primary target:',(out.bl_primary_target=='true').sum(),'| in Isaacson 2017 list:',(out.isaacson2017!='').sum())
import sys
if sys.stdout.isatty() or True: print(out[out.bl_target.notna()|(out.isaacson2017!='')][['gaia_candidate_id','dist_pc','reliability','bl_target','bl_instrument','bl_offset_arcmin','bl_min_eirp_W','bl_primary_target','isaacson2017']].to_string())
