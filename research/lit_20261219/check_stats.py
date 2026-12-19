"""Verify the effect sizes with matched-image resampling, for diagnosis only."""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
q=pd.read_csv('decomposition.csv')
g=q[q.method.eq('Official')].set_index('image')
for col in ('mse','bias2','residual'):
    diff=q[q.method.str.startswith('expanded')].groupby('image')[col].mean()-g[col]
    print('delta_'+col,diff.mean())
    if col=='mse':dm=diff
    if col=='bias2':dc=diff
draw=np.random.default_rng(42).integers(100,size=(10000,100))
a=np.asarray(dc)[draw].mean(1)
b=np.asarray(dm)[draw].mean(1)
print('nonpositive denominators',sum(b<=0),'fraction',dc.mean()/dm.mean(),'95pct',np.quantile(a[b>0]/b[b>0],[.025,.975]))
p=pd.read_csv('validation.csv').pivot(index='image',columns='model',values='psnr')
assert p.shape==(68,6)
for k in p:
 d=np.asarray(p[k]-p['Expanded42'])
 print(k,'dB',d.mean(),np.percentile(np.random.default_rng(42).choice(d,(10000,68)).mean(1),[2.5,97.5]))
for k in ['Official','Control','A','B','Full']:
 s=q[q.method.eq(k)].set_index('image')
 delta=[]
 for name in s.index:
  x=np.array(Image.open('../../results/real/'+k+'/'+name).convert('RGB'),dtype='float64')
  y=np.array(Image.open('../../data/real/Test/GT/'+name).convert('RGB'),dtype='float64')
  err=(x-y)/255
  delta.append(abs(err.mean()-s.loc[name,'bias'])+abs((err**2).mean()-s.loc[name,'mse']))
 assert max(delta)<1e-8,(k,max(delta))
 print(k,'per-pixel crosscheck OK')
