"""Descriptive three-bin standardization at identical initialization seed. No model fitting."""
import numpy as np
import pandas as pd
s=pd.read_csv("split_means.csv")
q=s.loc[s.subset.eq("fit"),"target"].quantile([1/3,2/3])
v=pd.read_csv("validation.csv").pivot(index="image",columns="model",values="psnr")
t=pd.read_csv("decomposition.csv").pivot(index="image",columns="method",values="psnr")
parts=[]
for name,gap in [('validation',v.Expanded42-v.Official),('external',t.expanded42-t.Official)]:
    ref=s.loc[s.subset.eq(name)].set_index('image')
    assert set(ref.index)==set(gap.index)
    ref['gap']=gap
    ref['tier']=pd.cut(ref.target,[-np.inf,*q,np.inf],labels=['lower','middle','upper'])
    stats=ref.groupby('tier',observed=True).gap.agg(['size','mean'])
    stats['prop']=stats['size']/len(ref)
    stats['subset']=name
    stats['wins']=ref.gap.gt(0).groupby(ref.tier,observed=True).sum()
    parts.append(stats)
a,b=parts
print(pd.concat(parts).to_string())
pd.concat(parts).to_csv('compare_mix.csv')
print('validation actual',a['prop']@a['mean'],'validation means with external proportions',b['prop']@a['mean'])
print('external actual',b['prop']@b['mean'],'external means with validation proportions',a['prop']@b['mean'])
