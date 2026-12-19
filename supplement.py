"""Generate linked ablations and multi-seed summaries, enforcing image alignment."""
from pathlib import Path
import json,pandas as pd,numpy as np
base=Path("results")
out=Path("docs")
def write(name,columns,rows):
    pd.DataFrame(rows,columns=columns).to_csv(out/(name+".csv"),index=False,float_format="%.4f")
def ablate():
    a={**json.load(open(base/'detection.json')),**json.load(open(base/'ablate_detect.json'))}
    data={k:pd.read_csv(out/(k+'.csv')).set_index('Method') for k in ('real','mine')}
    if (out/'cmuid.csv').is_file():data['cmuid']=pd.read_csv(out/'cmuid.csv').set_index('Method')
    rows=[]
    for k in ['Official','Control','A','B','Full','Blend']:
        rows.append([k,data['real'].at[k,'psnr'],data['mine'].at[k,'niqe'],*([data['cmuid'].at[k,'niqe']] if 'cmuid' in data else []),a[k]['mAP50'],a[k]['mAP'],a[k]['recall']])
    write('ablation',['Model','psnr','Haze NIQE',*(['CMUID NIQE'] if 'cmuid' in data else []),'AP50','AP50-95','Recall'],rows)
def multi():
    d=base/'expanded'
    rows=[]
    rng=np.random.default_rng(42)
    stats=[]
    for name in ['scratch','expanded42','expanded43','expanded44']:
        train=pd.read_csv(d/(name+'.csv'))
        assert list(train.step)==list(range(1201)) and np.isfinite(train.loss.iloc[1:]).all()
        best=train.val_psnr.idxmax()
        row=[name,best,train.val_psnr.loc[best]]
        for ds in ['real','sim']:
            x=pd.read_csv(d/f'{name}_{ds}.csv').set_index('image')
            b=pd.read_csv(base/ds/'Official/scores.csv').set_index('image')
            assert len(x)==len(b)==100 and x.index.is_unique and set(x.index)==set(b.index)
            x=x.loc[b.index]
            vals=x[['psnr','ssim','lpips']]
            assert np.isfinite(vals).all().all()
            vals.to_csv(d/f'{name}_{ds}_aligned.csv')
            row.extend(vals.mean().tolist() if ds=='real' else [vals.psnr.mean()])
            diff=(x.psnr-b.psnr).to_numpy()
            lo,hi=np.percentile(rng.choice(diff,(10000,len(diff))).mean(1),[2.5,97.5])
            stats.append([name,ds,diff.mean(),lo,hi,(diff>0).sum()])
        rows.append(row)
    write('expanded',['Run','Step','Val dB','psnr','ssim','lpips','Sim dB'],rows)
    write('extended_delta',['Run','Data','Delta','P2.5','P97.5','Wins'],stats)
    v=np.array([r[3:] for r in rows[1:]])
    print('expanded stats',v.mean(0),v.std(0,ddof=1))
    print(pd.read_csv(out/'expanded.csv').to_string(index=False))
    print(pd.read_csv(out/'extended_delta.csv').to_string(index=False))
if __name__=='__main__':
    ablate()
    if (base/'expanded/expanded44_sim.csv').is_file():multi()
