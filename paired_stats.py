"""PSNR / LPIPS uncertainty over paired images, keeping three runs together."""
from pathlib import Path
import numpy as np,pandas as pd
def data(ds,method):
    d=Path('results')
    if method.startswith('expanded'):
        return pd.read_csv(d/'expanded'/f'{method}_{ds}.csv').set_index('image').sort_index()
    a=pd.read_csv(d/ds/method/'scores.csv').set_index('image')
    b=pd.read_csv(d/ds/method/'iqa.csv').set_index('image')
    assert a.index.is_unique and b.index.is_unique and set(a.index)==set(b.index)
    return a.join(b).sort_index()
def run():
    rows=[]
    for ds in ['real','sim']:
        runs=[data(ds,'expanded'+str(i)) for i in (42,43,44)]
        assert all(x.index.equals(runs[0].index) for x in runs)
        for metric in ['psnr','lpips']:
            a=np.stack([r[metric].to_numpy() for r in runs])
            assert a.shape==(3,100)
            for k in ['Official','Full']:
                b=data(ds,k)
                assert b.index.equals(runs[0].index)
                delta=a.mean(0)-b[metric].to_numpy()
                lo,hi=np.percentile(np.random.default_rng(42).choice(delta,(10000,100)).mean(1),[2.5,97.5])
                rows.append([ds,metric,k,a.mean(),a.mean(1).std(ddof=1),delta.mean(),lo,hi])
    df=pd.DataFrame(rows,columns=['Set','Metric','Ref','Avg','SD','Delta','P2.5','P97.5'])
    df.to_csv('docs/paired_ext.csv',float_format='%.4f',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':run()
