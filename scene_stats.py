"""Matched scene differences. Resample images, do not treat model outputs as new cases."""
import numpy as np
import pandas as pd
from pathlib import Path
def compare(ds):
    root=Path('results',ds)
    a=pd.read_csv(root/'scores.csv')
    assert a.shape[0]==9*len(set(a.image))
    summaries=[]
    for k in ['Official','Control','A','B','Full','Blend','Expanded42','Raw','Gamma']:
        rows=a[a.method==k]
        ref=a[a.method=='Official'].set_index('image')
        z=rows.set_index('image').loc[ref.index]
        assert len(z)==len(ref)==z.index.nunique()
        delta=z.niqe-ref.niqe
        lo,hi=np.quantile(np.random.default_rng(42).choice(delta.values,(10000,len(delta))).mean(1),[.025,.975])
        summaries.append([k,len(z),z['mean'].mean(),delta.mean(),lo,hi,int((delta<0).sum())])
    table=pd.DataFrame(summaries,columns=['Method','N','Intensity','Delta','P2.5','P97.5','Wins'])
    table.to_csv(root/'paired.csv',index=False)
    print(ds,table.to_string(index=False))
    table[table.Method.isin(['Raw','Full','Blend','Expanded42'])].to_csv(f'docs/{ds}_delta.csv',index=False,float_format='%.4f')
if __name__=='__main__':
    for ds in ('cmuid','dshold'):
        if Path('results',ds,'scores.csv').is_file():compare(ds)
