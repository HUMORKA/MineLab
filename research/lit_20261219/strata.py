"""Use training-only quantiles. The reference-based groups are retrospective diagnostics."""
import pandas as pd, numpy as np
d=pd.read_csv('split_means.csv')
a=pd.read_csv('validation.csv')
b=pd.read_csv('decomposition.csv')
rows=[]
for field in ('target','input'):
    q=d.loc[d.subset.eq('fit'),field].quantile([1/3,2/3]).to_numpy()
    print(field,'training cutpoints',q)
    for subset in ('validation','external'):
        z=d.loc[d.subset.eq(subset)].set_index('image')
        if subset=='external':
            ref=b.loc[b.method.eq('Official')].set_index('image')
            ext=b.loc[b.method.str.startswith('expanded')].groupby('image')[['bias','psnr']].mean()
        else:
            ref=a.loc[a.model.eq('Official')].set_index('image')
            ext=a.loc[a.model.eq('Expanded42')].set_index('image')
        assert set(z.index)==set(ref.index)==set(ext.index)
        z['delta']=ext.psnr-ref.psnr
        z['official_bias']=ref.bias
        z['expanded_bias']=ext.bias
        for name,h in z.groupby(pd.cut(z[field],[-np.inf,*q,np.inf],labels=['lower','middle','upper']),observed=True):
            boot=np.random.default_rng(42).choice(h.delta,(10000,len(h))).mean(1)
            interval=np.quantile(boot,[.025,.975])
            rows.append([field,*q,subset,name,len(h),h.input.mean(),h.target.mean(),h.official_bias.mean(),h.expanded_bias.mean(),h.delta.mean(),*interval,(h.delta>0).sum()])
c=pd.DataFrame(rows,columns='group_by lower_cut upper_cut subset tier n input target official_bias expanded_bias d_psnr lo hi wins'.split())
c.to_csv('strata.csv',index=False)
print(c.round(5).to_string(index=False))
