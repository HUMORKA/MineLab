"""Descriptive split statistics, without fitting or selecting models."""
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
root=Path('../..')
src=root/'data/paired/LOLv2/Real_captured/Train'
files=[(row.subset,src/'Low'/row.image,src/'Normal'/row.image.replace("low","normal")) for row in pd.read_csv(root/'results/expanded/manifest.csv').itertuples()]
files.extend([('external',x,x.parent.parent/'GT'/x.name) for x in sorted((root/'data/real/Test/Input').glob('*.png'))])
def load(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB')).mean()/255
def pair(t):
    name,x,y=t
    a,b=load(x),load(y)
    return [name,x.name,a,b,b-a]
with ThreadPoolExecutor(5) as pool:
    df=pd.DataFrame(list(pool.map(pair,files)),columns=['subset','image','input','target','lift'])
assert sorted(df.subset.value_counts())==[68,100,621]
df.to_csv('split_means.csv',index=False)
print(df.groupby('subset')[['input','target','lift']].agg(['mean','median','std']).to_string())
t=pd.read_csv('decomposition.csv')
v=pd.read_csv('validation.csv')
for k,frame,names in [('validation',v,['Official','Expanded42']),('external',t.rename(columns={'method':'model'}),['Official','expanded42','expanded43','expanded44'])]:
    values=df.query('subset==@k').set_index('image')
    for m in names:
        e=frame[frame.model.eq(m)].set_index('image').bias
        assert set(e.index)==set(values.index)
        print(k,m,'avg output',round((values.target+e).mean(),6),'avg bias',round(e.mean(),6),'MAE',round(e.abs().mean(),6),'corr.input',round(e.corr(values.input),4))
