"""Read-only decomposition of per-image RGB MSE into mean-offset and residual terms."""
from pathlib import Path
import pandas as pd,numpy as np,torch
from PIL import Image
project=Path('../..')
root=project/'results'
paths=sorted((project/'data/real/Test/GT').glob('*.png'))
assert len(paths)==100
def means(ps):
    return pd.Series({p.name:np.asarray(Image.open(p).convert('RGB'),dtype=np.float64).mean()/255 for p in ps})
target=means(paths)
x=pd.read_csv(root/'real/Raw/scores.csv',index_col='image')['mean'].reindex(target.index)
frames={}
for k in ['Official','Control','A','B','Full','expanded42','expanded43','expanded44']:
    if k.startswith('expanded'):df=pd.read_csv(root/f'expanded/{k}_real.csv',index_col='image').rename(columns={'intensity':'mean'})
    else:df=pd.read_csv(root/'real'/k/'scores.csv',index_col='image')
    assert set(df.index)==set(target.index) and df.index.is_unique
    df=df.loc[target.index]
    offset=df['mean']-target
    mse=10**(-df.psnr/10)
    rest=mse-offset**2
    assert (rest>=-1e-9).all()
    rec=pd.DataFrame(dict(psnr=df.psnr,brightness=df['mean'],bias=offset,bias2=offset**2,mse=mse,residual=rest,dc_share=(offset**2)/mse))
    frames[k]=rec
s=pd.concat(frames,names=['method','image'])
s.to_csv('decomposition.csv')
print('target mean',round(target.mean(),6),'input median',round(x.median(),6))
a=s.groupby(level=0,sort=False).mean()
a['dc_pct']=a.bias2/a.mse*100
a['n_over']=s.bias.gt(0).groupby(level=0).sum()
a['MAE_brightness']=s.bias.abs().groupby(level=0).mean()
print(a.round(6).to_string())
a.to_csv('decomposition_summary.csv')
for k in ('Control','A','B','Full','expanded42','expanded43','expanded44'):
    ref={'Full':'B','B':'A','A':'Control'}.get(k,'Official')
    d=frames[k].psnr-frames[ref].psnr
    print(k,'minus',ref,'dB/win/paired95',round(d.mean(),6),sum(d>0),np.round(np.quantile(np.random.default_rng(42).choice(d,(10000,100)).mean(1),[.025,.975]),6))
v=a.loc[['expanded42','expanded43','expanded44']].mean()
o=a.loc['Official']
print('mean delta MSE, bias squared, residual, share',v.mse-o.mse,v.bias2-o.bias2,v.residual-o.residual,(v.bias2-o.bias2)/(v.mse-o.mse))
for name in ['B','Full','expanded/expanded42','expanded/expanded43','expanded/expanded44']:
    ck=torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True)
    print(name,[(k,float(v)) for k,v in ck.items() if k.endswith('bottleneck.scale')])
