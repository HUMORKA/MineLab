"""Paired 8-bit evaluation of frozen, validation-selected adapters, no test-time fitting."""
from runner import *
from evaluate import metrics, rgb
from concurrent.futures import ThreadPoolExecutor
import os
def adapters(b):
    obj={'R0':Branch('R0',b,42).eval()}
    chosen=[]
    for seed in C['seeds']:
        sub=D/f's{seed}'
        sel=json.loads((sub/'selection.json').read_text())
        summary=pd.read_csv(sub/'summary.csv')
        assert len(summary)==20 and selection(summary)==sel
        paths=pd.read_csv(sub/'loss.csv')
        assert len(paths)==4800 and np.isfinite(paths.drop(columns='group')).all().all()
        assert paths.groupby('group').step.nunique().eq(1200).all()
        for k in RUNS:
            for rule,i in sel[k].items():
                label=f'{k}_{seed}_{i}' if i else 'R0'
                if label not in obj:obj[label]=load_branch(b,k,seed,i)
                a=summary[summary.group.eq(k)&summary.step.eq(i)].iloc[0]
                chosen.append([k,seed,rule,i,label,a.psnr,a.lpips,a.dark,a.mid,a.bright,a.worst,sha(sub/f'{k}_{i}.pt')])
    ch=pd.DataFrame(chosen,columns='group seed rule step model val_psnr val_lpips dark mid bright worst sha256'.split())
    ch.to_csv(D/'picks.csv',index=False)
    print(ch.iloc[:,:6].to_string(index=False),flush=True)
    return obj,ch
def files(ds):
    if ds=='real':
        z=ROOT/'data/real/Test'
        return [(p,z/'GT'/p.name) for p in sorted((z/'Input').glob('*.png'))]
    if ds=='sim':
        z=ROOT/'data/sim/Test'
        return [(p,z/'Normal'/p.name) for p in sorted((z/'Low').glob('*.png'))]
def score(a,y):
    return metrics(a,y)
@torch.no_grad()
def evaluate(ds,b,models,lp,folder):
    pairs=files(ds)
    assert len(pairs)==100
    buffer=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for n,(inp,gt) in enumerate(pairs):
            x=read(inp).float()/255
            y=read(gt).float()/255
            t=b(x)
            ref=rgb(y)
            for label,m in models.items():
                z=(m(t)*255).round()/255
                im=rgb(z)
                v=float(lp(z,y).item())
                fut=pool.submit(score,im,ref)
                buffer.append((label,inp.name,fut,v,(im.mean()-ref.mean())/255,im.mean()/255,ref.mean()/255))
            if n%20==19:print(ds,n+1,'of 100',time.asctime(),flush=True)
        rows=[[k,im,*f.result(),v,bias,mu,target] for k,im,f,v,bias,mu,target in buffer]
    vals=pd.DataFrame(rows,columns='model image psnr ssim lpips bias intensity target'.split())
    assert vals.groupby('model').size().eq(100).all() and np.isfinite(vals.iloc[:,2:]).all().all()
    vals.to_csv(folder/f'{ds}_scores.csv',index=False)
    orig=pd.read_csv(ROOT/f'results/{ds}/Official/scores.csv').merge(pd.read_csv(ROOT/f'results/{ds}/Official/iqa.csv'),on='image').set_index('image')
    baseline=vals[vals.model.eq('R0')].set_index('image')
    assert set(orig.index)==set(baseline.index)
    for col,tol in [('psnr',.002),('lpips',.0003),('ssim',.0001)]:
        d=(baseline[col]-orig[col]).abs()
        print('R0',ds,col,'mean absolute difference',float(d.mean()),'max',float(d.max()))
        assert d.mean()<tol
    return vals
def summarize_test(ds,vals,picks,folder):
    vals=vals.copy()
    vals['abs_bias']=vals.bias.abs()
    names=['psnr','ssim','lpips','bias','abs_bias']
    ref=vals[vals.model.eq('R0')].set_index('image')[names].sort_index()
    byseed=[]
    rows=[]
    boot=np.random.default_rng(42).integers(len(ref),size=(10000,len(ref)))
    for (k,rule),selected in picks.groupby(['group','rule']):
        group=[]
        for row in selected.itertuples():
            a=vals[vals.model.eq(row.model)].set_index('image')[names].sort_index()
            assert a.index.equals(ref.index)
            byseed.append([ds,k,rule,row.seed,row.step,*a.mean().values])
            group.append(a.values)
        g=np.stack(group)
        assert len(g)==3
        for i,metric in enumerate(names):
            d=g[:,:,i].mean(0)-ref[metric].to_numpy()
            lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
            wins=(d>1e-10).sum() if metric in ['psnr','ssim'] else (d < -1e-10).sum()
            rows.append([ds,k,rule,metric,ref[metric].mean(),g[:,:,i].mean(),g[:,:,i].mean(1).std(ddof=1),d.mean(),lo,hi,wins])
    a=pd.DataFrame(rows,columns='dataset group rule metric R0 mean sd delta lo hi wins'.split())
    a.to_csv(folder/f'{ds}_delta.csv',index=False)
    pd.DataFrame(byseed,columns=['dataset','group','rule','seed','step',*names]).to_csv(folder/f'{ds}_seeds.csv',index=False)
    print(a.query("metric=='psnr'").round(6).to_string(index=False),flush=True)
def main():
    torch.set_num_threads(4)
    b=Frozen()
    models,picks=adapters(b)
    lp=pyiqa.create_metric('lpips',device='cuda').eval().requires_grad_(False)
    for ds in ['real','sim']:
        vals=evaluate(ds,b,models,lp,D)
        summarize_test(ds,vals,picks,D)
    print('EVALUATION COMPLETE')
if __name__=='__main__':main()
