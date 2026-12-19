"""Deterministic ridge regression and predeclared internal selection, frozen external comparison."""
from frame_features import *
def fit():
    arr=np.load(OUT/'fit.npz')
    fit=pd.read_csv(D/'manifest.csv').query("subset=='fit'").image.tolist()
    assert list(arr['name'])==fit and len(fit)==621
    v=torch.from_numpy(arr['values']).double()
    x,y=v[:,:-1],v[:,-1]
    mu,sd=x.mean(0),x.std(0).clamp_min(1e-6)
    z=(x-mu)/sd
    objects={}
    print('feature count',z.shape[1],'response',y.mean().item(),y.std().item())
    for ridge in [.1,1.]:
        beta=torch.linalg.solve(z.T@z+ridge*len(z)*torch.eye(z.size(1),dtype=z.dtype),z.T@(y-y.mean()))
        for intercept in [0,1]:
            for scale in [.5,1.]:
                k=f"F{int(ridge*10)}_{intercept}_{int(scale*10)}"
                pars=dict(mu=mu,sd=sd,beta=beta,bias=intercept*y.mean(),strength=torch.tensor(scale))
                m=Frame(pars)
                torch.save(m.state_dict(),OUT/(k+'.pt'))
                objects[k]=m.cuda().eval()
    return objects
def load_frame(k):
    return Frame(torch.load(OUT/(k+'.pt'),map_location='cpu',weights_only=True)).cuda().eval()
@torch.no_grad()
def select_frame(b,lp):
    models={'R0':Branch('R0',b,42).eval(),**fit()}
    assert len(models)==9
    names=pd.read_csv(D/'manifest.csv').query("subset=='validation'").image.to_list()
    thresholds=json.loads((D/'meta.json').read_text())['thresholds']
    res=[]
    for i in range(0,len(names),2):
        x,y=read_pairs(names[i:i+2])
        t=b(x)
        tiers=np.searchsorted(thresholds,y.double().mean((1,2,3)).cpu().numpy())
        for k,m in models.items():
            z=m(t)
            err=z-y
            vals=torch.stack([-10*mean(err.square()).log10(),lp(z,y).reshape(-1),mean(err)],1).cpu().numpy()
            for p,tier,v in zip(names[i:i+2],tiers,vals):res.append([p,k,tier,*v])
    a=pd.DataFrame(res,columns='image model tier psnr lpips bias'.split())
    r=a.query("model=='R0'").set_index('image')
    assert abs(r.psnr.mean()-23.342012)<.002
    a['delta']=a.psnr-a.image.map(r.psnr)
    a.to_csv(OUT/'validation.csv',index=False)
    s=a.groupby('model')[['psnr','lpips','bias','delta']].mean()
    s=s.join(a.groupby(['model','tier']).delta.mean().unstack().set_axis(['dark','mid','bright'],axis=1))
    s['worst']=s[['dark','mid','bright']].min(1)
    s.to_csv(OUT/'summary.csv')
    print(s.round(6).to_string())
    sel={rule:s.sort_values([target,'lpips'],ascending=[False,True]).index[0] for rule,target in [('mean','psnr'),('robust','worst')]}
    (OUT/'picks.json').write_text(json.dumps(sel,indent=2))
    print('FRAME SELECTED',sel,flush=True)
    return {k:models[k] for k in dict.fromkeys(['R0',*sel.values()])},sel
def test(b,lp,models,sel):
    for ds in ['real','sim']:
        vals=evaluate(ds,b,models,lp,OUT)
        stats=[]
        ref=vals[vals.model.eq('R0')].set_index('image')
        for rule,k in sel.items():
            v=vals[vals.model.eq(k)].set_index('image')
            for col in ['psnr','lpips','ssim','bias']:
                diff=(v[col]-ref[col]).to_numpy()
                ci=np.quantile(np.random.default_rng(42).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
                stats.append([rule,k,col,ref[col].mean(),v[col].mean(),diff.mean(),*ci])
        z=pd.DataFrame(stats,columns='rule model metric R0 mean delta lo hi'.split())
        print(ds,z.round(6).to_string(index=False))
        z.to_csv(OUT/f'{ds}_delta.csv',index=False)
if __name__=='__main__':
    torch.set_num_threads(3)
    b=Frozen()
    lp=pyiqa.create_metric('lpips',device='cuda').eval().requires_grad_(False)
    models,sel=select_frame(b,lp)
    test(b,lp,models,sel)
    print('FRAME COMPLETE')

