"""Recompute legacy figure data from retained simulation endpoints. Stdlib by default."""
import argparse, csv, gzip, hashlib, json, os, sys
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE/'inputs.json').read_text('utf8'))
D = PARAMS['fig4']
LIMITS = ('Tlow', 'Thigh', 'dp', 'LPin', 'LPdef', 'cond')
STATE = ('RH_heat', 'RH_resistance', 'LP_flow', 'LP_eta')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_data():
    for name, expected in PARAMS['data_sha256'].items():
        assert digest(HERE/name) == expected, name
    states, records, counts = {}, {}, Counter()
    with (HERE/'states.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            block = row['block']
            i, seed = int(row['i']), int(row['seed'])
            assert 0 <= i < D['histories_each']
            assert D['source_seed_offsets'][block] + 31*i + 7 == seed
            assert seed not in states and int(row['review0']) <= 44
            assert 14.10-1e-8 <= float(row['balance']) < 18.30-1e-8
            states[seed] = tuple(float(row[k]) for k in STATE)
            counts[block] += 1
    assert counts == D['retained'] and len(states) == 247
    with gzip.open(HERE/'endpoints.csv.gz', 'rt', encoding='utf8') as f:
        for row in csv.DictReader(f):
            key = (int(row['seed']), float(row['load_MW']),
                   float(row['RH_recovery']), float(row['LP_recovery']))
            assert key[0] in states and key not in records
            records[key] = {k: float(v) for k, v in row.items()}
    assert len(records) == 247*3*2*2
    return states, records


def margins(r, eos=False):
    dp = r['dp_eos_Pa' if eos else 'dp_Pa']
    g = (D['dp_limit_Pa']-dp)/D['dp_scale_Pa']
    return tuple(g if k == 'dp' else r[k] for k in LIMITS)


def volume_change(a, b, eos=False):
    c0, c1 = D['hydraulic_coefficients']
    def resistance(r):
        return c0*r['flow'] + c1*r['flow']**2
    name = 'dp_eos_Pa' if eos else 'dp_Pa'
    return 100 * (b[name]/a[name] * resistance(a)/resistance(b) - 1)


def fig4(states, records, show):
    points = []
    for load, expect in [(1.080, 247), (1.145, 188), (1.210, 198)]:
        for rh in (0., .75):
            cells, pairs, excursions = Counter(), [], Counter()
            for seed in sorted(states):
                a, b = (records[seed,load,rh,lp] for lp in (.65,.85))
                before, after = margins(a), margins(b)
                x, y = b['LPdef'] - a['LPdef'], min(after) - min(before)
                dy_eos = min(margins(b,True)) - min(margins(a,True))
                binding = LIMITS[after.index(min(after))]
                assert y != 0
                cells[binding, y < 0] += 1
                excursions[min(before)<0, min(after)<0] += 1
                pairs.append((x,y,dy_eos))
                if load == 1.210:
                    points.append((seed,load,rh,x,y,binding,dy_eos))
            lp_up = sum(x>0 for x,y,d in pairs)
            down = sum(y<0 for x,y,d in pairs)
            down_eos = sum(d<0 for x,y,d in pairs)
            assert down == (expect if rh == 0 else 0)
            show(f'{load:.3f} MW RH={rh:.2f}  LP up {lp_up}  minimum down {down}  EOS down {down_eos}')
            if load != 1.210:
                continue
            assert lp_up == 247
            if rh == 0:
                assert cells == {('dp',True):150, ('dp',False):29, ('Tlow',True):48,
                                 ('Tlow',False):3, ('cond',False):17}
                assert excursions == {(True,True):4, (False,True):10, (False,False):233}
                assert down_eos == 197 and sum((y<0)!=(d<0) for x,y,d in pairs)==1
                show('Outside limits at 65% LP 4, at 85% LP 14, new 10, resolved 0')
                rows = [(records[s,load,rh,.65],records[s,load,rh,.85]) for s in states]
                dm = median(100*(b['flow']/a['flow']-1) for a,b in rows)
                assert round(dm,2) == -.11
                show(f'Median mass flow change {dm:.6f}%')
                for eos, dpname, dv0, dp0 in [(False,'dp_Pa',2.73,53.7),(True,'dp_eos_Pa',2.64,51.8)]:
                    dv = median(volume_change(a,b,eos) for a,b in rows)
                    dp = median(b[dpname]-a[dpname] for a,b in rows)
                    assert round(dv,2)==dv0 and round(dp,1)==dp0
                    show(f'{dpname}  median specific volume change {dv:.6f}%  median drop change {dp:.6f} Pa')
            else:
                assert cells == {('cond',False):247} and down_eos == 0
            for k in ['dp','Tlow','cond']:
                if cells[k,True] + cells[k,False]:
                    show(f'  {k:<6}  lower {cells[k,True]}  higher {cells[k,False]}')
    assert len(points) == 494
    return points


def fig6(show):
    t = PARAMS['fig6']
    price, fee = t['base_charge'], t['threshold_charge']
    assert (price,fee)==(4.20,16)
    for panel, (g,r) in t['joint_and_individual'].items():
        assert (g < r)==(panel=='a')
        lo, mid, hi = t['crossings']
        assert t['review'] < lo < min(g,r) < mid < max(g,r) < hi
        for x in (lo,mid,hi):
            charges = lambda start: price + fee * (x<=start)
            dc = charges(g)-charges(r)
            dt = min(x,g)-min(x,r)
            symbolic = '0' if x==lo else 'g-r' if x==hi else 'g-X' if g<r else 'X-r'
            assert dt == {'0':0,'g-r':g-r,'g-X':g-x,'X-r':x-r}[symbolic]
            assert dc == (0 if x!=mid else -16 if panel=='a' else 16)
            position = {lo:'before both',mid:'between starts',hi:'after both'}[x]
            show(f'Fig. 6({panel}) {position:<15} charge {dc:3.0f}  service time {symbolic}')


def operator_replay(engine, states, records):
    # Optional. Requires the original frozen operator and steam-property assets.
    sys.dont_write_bytecode = True
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[k]='1'
    if os.name=='nt':
        import ctypes as c
        lib=c.WinDLL('kernel32',use_last_error=True)
        lib.GetCurrentProcess.restype=c.c_void_p
        lib.SetPriorityClass.argtypes=[c.c_void_p,c.c_uint]
        assert lib.SetPriorityClass(lib.GetCurrentProcess(),0x00004000)
    sys.path.insert(0,str(engine.resolve()))
    import numpy as np
    from c5_v004_domain_and_physics import get_shared_operator_v4
    import torch
    torch.set_num_threads(1)
    op=get_shared_operator_v4()
    assert np.max(np.abs(op.hyd_coef-D['hydraulic_coefficients']))<1e-9
    maxg=maxdp=maxflow=0.
    for (seed,load,rh,lp),r in records.items():
        v=np.array(states[seed])*np.array([1-rh,1-rh,1-lp,1-lp])
        for eos in [False,True]:
            z=op.predict_steady_physical_and_jacobian(v,load,d_hp_unk=0.,use_exact_eos=eos)
            maxg=max(maxg,np.max(np.abs(z['g_margins']-margins(r,eos))))
            maxdp=max(maxdp,abs(z['dp_rh_pa']-r['dp_eos_Pa' if eos else 'dp_Pa']))
            maxflow=max(maxflow,abs(z['y_steady'][7]-r['flow']))
    print(f'{len(records)*2} evaluations. Max absolute error in margins {maxg:.3g}, dp {maxdp:.3g} Pa, flow {maxflow:.3g}')
    assert maxg<1e-7 and maxdp<1e-4 and maxflow<1e-7


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions by running Python without -O.')
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--points',action='store_true',help='Print the 494 Figure 4 points as CSV.')
    mode.add_argument('--operator',type=Path,help='Optional local directory containing the original simulator engine.')
    a=p.parse_args()
    states,records=read_data()
    output=(lambda *args: None) if a.points else print
    points=fig4(states,records,output)
    fig6(output)
    if a.operator:
        operator_replay(a.operator,states,records)
    if a.points:
        w=csv.writer(sys.stdout,lineterminator='\n')
        w.writerow(('seed','load_MW','RH_recovery','LP_margin_delta','minimum_delta','binding_85','minimum_delta_eos'))
        w.writerows(points)
    else:
        print('All Fig. 4 and Fig. 6 checks passed.')


if __name__=='__main__':
    main()
