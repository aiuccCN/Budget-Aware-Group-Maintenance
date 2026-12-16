"""Independent scalar reconstruction of every plan and every changed decision."""
from run import *
import pandas as pd
codes=['nominal','reduce5','reduce10','R2','R3','L2','L3','R2L2','R2L3','R3L2','R3L3','carry']
def verify(m,p):
    # Reconstruct physical states, direct cash flows and the 114 planner
    # variables using scalar loops, without using the generated transition tree.
    x=np.zeros(114);x[90:94]=m['ini']
    paid=[];timer=0;b=m['spec'][5];fee=m['spec'][4]
    for h,code in enumerate(p['a']):
        s=18*h;d=90+4*h
        assert np.max(np.abs(x[d:d+4]-p['d'][h]))<1.e-8
        assert (timer>0)==(code==11)
        if code<3:
            if code:x[s+6+code]=1.
            cmd=m['u'][h]
            actual=max(1.080,(1.-.05*code)*cmd)
            assert not(code==2 and cmd*.95<=1.080)
            a=.86+.30*(max(actual-1.06,0.)/.14)**1.25
            n=.86+.30*(max(cmd-1.06,0.)/.14)**1.25
            x[d+4:d+8]=x[d:d+4]+m['inc'][h]*a/n
        else:
            x[d+4:d+8]=x[d:d+4]
            x[s+6]=1.
            if not timer:
                x[s+5]=1.;b-=fee
                for k,tag in enumerate(['R2','R3','L2','L3'],1):
                    if tag not in codes[code]:continue
                    timer=max(timer,m['dur'][k]);x[s+k]=1.;b-=m['cash'][k]
                    for q in range(2):
                        j=(2 if k>2 else 0)+q
                        x[s+8+2*k+q]=x[d+j]
                        x[d+4+j]=m['resid'][k]*x[d+j]
            timer-=1
        assert b>=-1.e-7 and abs(p['cash'][h]-b)<1.e-7
    assert timer==0 and np.max(np.abs(x[-4:]-p['d'][-1]))<1.e-8
    assert np.all(x<=m['ub']+1.e-7) and np.all(x>=m['lb']-1.e-7)
    y=m['A']@x
    assert np.all(y<=m['hi']+1.e-7) and np.all(y>=m['lo']-1.e-7)
    assert abs(float(x@m['c'])-p['J'])<1.e-7

def plan_row(head,tr,arm,phase,plan,calls):
    g=plan['gap'];fst=plan['stage_gap'][0]
    assert g>=-1.e-7 and abs(g-sum(plan['stage_gap']))<1.e-7
    assert abs((plan['J']-head['optimum'])-g)<1.e-7
    a=plan['a'];starts=sum(3<=w<11 for w in a)
    return dict(**head,method=arm,mode=phase,J=plan['J'],gap=max(0.,g),hit=int(g<=1.e-7),
                first_gap=max(0.,fst),first_hit=int(fst<=1.e-7),remaining_gap=max(0.,g-fst),
                first=codes[a[0]],plan=' '.join(codes[v] for v in a),first_joint=int(7<=a[0]<11),joins=sum(7<=w<11 for w in a),
                starts=starts,offline=sum(w>=3 for w in a),setup_paid=starts*head['fee'],cash_paid=sum(plan['paid']),
                n_search=len(calls),transitions=sum(t['steps'] for t in calls),
                wall_s=sum(t['wall'] for t in calls),cpu_s=sum(t['cpu'] for t in calls))

def check():
    check_lock()
    records=bank()
    certs={(u['id'],int(u['fee_idx'])):u for u in read_table('exact.csv')}
    paths, calls=[],[]
    assert len(certs)==160
    all_states=list(zipfile.ZipFile(D/'inputs.zip').namelist())
    assert len(set(all_states))==160
    zf=zipfile.ZipFile(D/'inputs.zip')
    for rec in records:
        for j,fee in enumerate(FEES):
            name=f"{rec['id']}_f{j}"
            m,tr,V,rule=system(zf,rec,j,certs)
            all_cost=tr['loss'][tr['path']].sum(1)
            v=all_cost.min()
            first_allowed=np.flatnonzero(tr['child'][0]>=0)
            assert 7 in first_allowed and len(first_allowed)>1
            base={k:rec[k] for k in ['id','stratum','scenario','r','profile','seed','s']}
            base.update(fee=fee,fee_idx=j,optimum=float(v))
            for repeat in range(5):
                src=D/'tasks'/f"{name}_o{repeat+1}.json";row=json.loads(src.read_text('utf8'))
                assert row['rep']==repeat+1 and row['id']==rec['id']
                assert row['fee']==fee and row['seed']==rec['seed'] and abs(row['exact']-v)<1.e-7
                assert set(row['arms'])=={'DP','PSO','PPO','PSO_R'}
                expected_seed=30000000+100000*rec['stratum']+500*rec['r']+100*j+10*repeat
                assert expected_seed==row['optimizer_seed']
                head=dict(**base,rep=repeat+1,optimizer_seed=expected_seed)
                for arm,z in row['arms'].items():
                    assert z['frozen']['a'][0]==z['replan']['a'][0]
                    if arm=='DP':
                        assert not z['calls'] and z['replan']['gap']<=1.e-7
                    else:
                        assert z['calls'][0]['plan']==z['frozen']['a']
                        used=[h for h,u in enumerate(z['replan']['nodes'][:-1]) if (tr['child'][u]>=0).sum()>1]
                        assert used==[t['h'] for t in z['calls']]
                    for t in z['calls']:
                        h=t['h'];b=5-h;u=t['node']
                        assert t['optimizer_seed']==expected_seed+h and t['steps']==(20000 if arm=='PPO' else (20000//b)*b)
                        assert u==z['replan']['nodes'][h] and t['plan'][0]==z['replan']['a'][h]
                        assert len(t['plan'])==b
                        for a in t['plan']:
                            u=tr['child'][u,a];assert u>=0
                        assert tr['depth'][u]==5
                        calls.append(dict(**head,method=arm,h=h,steps=t['steps'],action=codes[t['plan'][0]],
                                          call_seed=t['optimizer_seed'],issued=' '.join(codes[a] for a in t['plan']),wall_s=t['wall'],cpu_s=t['cpu']))
                    for mode in ['frozen','replan']:
                        pp=z[mode];verify(m,pp)
                        assert np.all(tr['child'][pp['nodes'][:-1],pp['a']]==pp['nodes'][1:])
                        nxtcalls=z['calls'] if mode=='replan' else z['calls'][:1]
                        paths.append(plan_row(head,tr,arm,mode,pp,nxtcalls))
    df=pd.DataFrame(paths)
    assert len(df)==6400 and not df.duplicated(['id','fee','rep','method','mode']).any()
    assert len(list((D/'tasks').glob('*.json')))==800

    zf.close()
    df.to_csv(D/'verified_paths.csv',index=False)
    c=pd.DataFrame(calls);c.to_csv(D/'solver_calls.csv',index=False)
    print('Verified',len(df),'plans,',len(certs),'exact minima,',len(c),'stochastic searches.')
    print(c.groupby('method').agg(n=('wall_s','size'),wall_s=('wall_s','mean'),cpu_s=('cpu_s','mean'),steps=('steps','sum')))
if __name__=='__main__':check()
