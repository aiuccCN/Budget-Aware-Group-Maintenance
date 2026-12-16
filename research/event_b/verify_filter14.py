"""Independent scalar check of each post-repair paired forecast.

Requires only the Python standard library, predictor_4d_frozen.json, the three
uncertainty CSVs and the compact filter_inputs.csv. Pass --extract to derive
filter_inputs.csv from the source histories. Numerical integration replaces
the production code's analytic normal moments. Variances are updated as
scalars rather than by a Joseph-form covariance matrix.
"""
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
import csv
import json
import sys
import hashlib

ROOT=Path(__file__).resolve().parent
config=ROOT.parent/'engine_b'/'predictor_4d_frozen.json'
lock=json.loads((ROOT/'coverage_lock.json').read_text('utf8'))
assert hashlib.sha256(config.read_bytes()).hexdigest()==lock['sha256']['engine_b/'+config.name]
par=json.loads(config.read_text('utf-8-sig'))
coords=('RH_heat_transfer','RH_resistance','LP_flow_capacity','LP_efficiency')
jobs={1:(.35,.06,.15),2:(.75,.05,.60),3:(.95,.02,.92)}


def read(name):
    with (ROOT/(name+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def stress(load):
    return .86+.30*(max(0.,float(load)-1.06)/.14)**1.25


def extract():
    ev=read('uncertainty_events')
    entries=[]
    for history in read('uncertainty_histories'):
        seed=history['seed']
        f=ROOT/'raw'/(seed+'.json')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==history['source_sha256']
        tr=json.loads(f.read_text('utf8'))['trace']
        age=[600.]*4
        before=[]
        for t in tr:
            before.append(age.copy())
            for k in range(4):
                level=t['crh'] if k<2 else t['clp']
                if level and (level!=1 or k==0):
                    age[k]*=1.-jobs[level][2]
                if t['hours']>0:
                    age[k]+=t['hours']*stress(t['load'])
        for e in ev:
            if seed!=e['seed'] or e['A']!='eligible':
                continue
            j=int(e['A_period'])
            a=tr[j]
            b=tr[int(e['B_period'])] if e['B']=='eligible' else None
            c=tr[int(e['C_period'])] if e['C']=='eligible' else None
            if b:
                assert 'x' not in b and b['hours']==72.
            if c:
                assert c['hours']==72. and 'x' in c and c['obs_load']==b['load']
            for k,coordinate in enumerate(coords):
                lv=a['crh'] if k<2 else a['clp']
                if not lv:
                    continue
                assert lv in (2,3)
                p=a['P'][k]
                entries.append(dict(seed=seed,start=e['start'],coordinate=coordinate,repair_level=lv,
                    age=before[j][k],level=a['level'][k],drift=a['drift'][k],
                    p00=p[0][0],p01=p[0][1],p11=p[1][1],truth_A=a['after'][k],
                    load_B=b['load'] if b else None,truth_B=b['after'][k] if b else None,
                    obs_at_C=c['x'][k] if c else None,obs_var_at_C=c['variance'][k] if c else None,
                    load_C=c['load'] if c else None,truth_C=c['after'][k] if c else None))
    with (ROOT/'filter_inputs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)
    print('Extracted',len(entries),'state records at the start of the completion update.')


@lru_cache(None)
def residual_moments(lv):
    # Simpson quadrature of the continuous part, plus the clipped tail masses.
    mu,sd,_=jobs[lv]
    dist=NormalDist(mu,sd)
    lo,hi=.05,.995
    N=20000
    dx=(hi-lo)/N
    def moment(order):
        acc=0.
        for i in range(N+1):
            x=lo+i*dx
            weight=1 if i in (0,N) else 4 if i%2 else 2
            acc+=weight*dist.pdf(x)*(1.-x)**order
        return dx*acc/3.+dist.cdf(lo)*(1.-lo)**order+(1.-dist.cdf(hi))*(1.-hi)**order
    m=moment(1)
    return m,moment(2)-m*m


def clipped(v):
    return min(1.,max(0.,v))


def drift(v):
    return min(.065,max(.002,v))


def predict(r,k,use_jump):
    repair=int(r['repair_level'])
    x,v,p,c,q,age=(float(r[tag]) for tag in ['level','drift','p00','p01','p11','age'])
    phi=par['phi_4d'][k]
    scale=par['var_scale_hp'][0][k]*par['post_repair_var_mult'][k]
    rem,rv=residual_moments(repair)
    aging=lambda a: 1.+.38*(a/2400.)**1.2
    gamma=aging((1.-jobs[repair][2])*age)/aging(age)
    p=rem*rem*p+(rv*(x*x+p) if use_jump else 0.)
    x,v,c,q=clipped(rem*x),drift(gamma*v),rem*gamma*c,gamma*gamma*q
    yield 'A',x,p
    if not r['load_B']:
        return
    a=stress(r['load_B'])
    x=clipped(x+a*v)
    v=drift(phi*v+(1.-phi)*par['drift_prior_4d'][k])
    p=p+2.*a*c+a*a*q+par['q_lvl_4d'][k]
    c=phi*(c+a*q)
    q=phi*phi*q+par['q_drf_4d'][k]
    yield 'B',x,p*scale
    if not r['load_C']:
        return
    # A scalar innovation changes both level and drift before the next forecast.
    innovation=clipped(float(r['obs_at_C']))-x
    den=p+max(4.e-4,float(r['obs_var_at_C']))
    x,v=clipped(x+p*innovation/den),drift(v+c*innovation/den)
    p,c,q=p-p*p/den,c-p*c/den,q-c*c/den
    a=stress(r['load_C'])
    yield 'C',clipped(x+a*v),(p+2.*a*c+a*a*q+par['q_lvl_4d'][k])*scale


def verify():
    def ident(r):
        return (r['seed'],r['start'],r['coordinate'])
    rows=read('uncertainty_pairs')
    target={(ident(r),r['stage']):r for r in rows}
    seen=set()
    max_mean=max_var=0.
    for r in read('filter_inputs'):
        k=coords.index(r['coordinate'])
        for arm in ['full','shadow']:
            for s,x,p in predict(r,k,arm=='full'):
                source=target[(ident(r),s)]
                assert float(source['truth'])==float(r['truth_'+s])
                max_mean=max(max_mean,abs(x-float(source['mean_'+arm])))
                max_var=max(max_var,abs(p-float(source['var_'+arm])))
                key=(ident(r),s,arm)
                assert key not in seen
                seen.add(key)
    assert len(seen)==2*len(rows)==2*len(target)
    print(len(seen),'independently recomputed estimates. Max absolute errors',max_mean,max_var)
    assert max_mean<1e-10 and max_var<1e-12


if __name__=='__main__':
    if '--extract' in sys.argv:
        extract()
    verify()
