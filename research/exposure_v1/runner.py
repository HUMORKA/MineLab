"""R0-R4: one immutable feature extractor, independent trainable parameters and optimizers."""
from pathlib import Path
import torch, sys, hashlib, math, time, random, copy, json, csv
from torch import nn
import torch.nn.functional as F
import numpy as np, pandas as pd, pyiqa, yaml
from PIL import Image
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
sys.path.insert(0,str(ROOT))
from core import baseline
from paired import batch
from head import ExposureResidual
C=yaml.safe_load((D/'protocol.yml').read_text())
REAL=ROOT/'data/paired/LOLv2/Real_captured'
BASE=ROOT/'RetinexMamba/pretrained_weights/LOL_v2_real.pth'
RUNS=['R1','R2','R3','R4']
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(p):
    with Image.open(p) as im:return torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1).unsqueeze(0).cuda()
def mean(a):return a.mean((1,2,3))
class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=baseline().cuda().eval().requires_grad_(False)
        self.cache={}
        model=self.net.body[0].denoiser
        def capture(key):
            def save(m,inputs):
                self.cache[key]=inputs[0]
            return save
        model.register_forward_pre_hook(capture('skip'))
        model.mapping.register_forward_pre_hook(capture('fea'))
    @property
    def mapping(self):return self.net.body[0].denoiser.mapping
    @torch.no_grad()
    def forward(self,x):
        h,w=x.shape[-2:]
        xp=F.pad(x,(0,-w%8,0,-h%8),mode='reflect')
        raw=self.net(xp)
        return (x,self.cache.pop('fea'),self.cache.pop('skip'),raw[:,:,:h,:w].clamp(0,1))
class Branch(nn.Module):
    def __init__(self,k,b,seed):
        super().__init__()
        assert k in RUNS+['R0']
        self.k=k
        self.mapping=copy.deepcopy(b.mapping).requires_grad_(True) if k in ('R1','R4') else None
        torch.manual_seed(seed)
        self.head=ExposureResidual(local=k in ('R3','R4')).cuda() if k in ('R2','R3','R4') else None
    def forward(self,t):
        x,f,skip,y=t
        if self.mapping is not None:
            y=(self.mapping(f)+skip)[:,:,:x.shape[-2],:x.shape[-1]].clamp(0,1)
        return self.head(x,y) if self.head is not None else y
def load_branch(b,k,seed,step,folder=D):
    m=Branch(k,b,seed)
    if k!='R0':
        m.load_state_dict(torch.load(folder/f's{seed}/{k}_{step}.pt',weights_only=True,map_location='cpu'))
    return m.eval()
def prepare():
    mf=pd.read_csv(D/'manifest.csv')
    assert len(mf)==689 and mf.image.is_unique
    fit=mf.query("subset=='fit'").image.tolist()
    val=mf.query("subset=='validation'").image.tolist()
    assert len(fit)==621 and len(val)==68
    def pair(name):return REAL/'Train/Low'/name,REAL/'Train/Normal'/name.replace('low','normal')
    def keys(names):return {sha(pair(n)[0]) for n in names}
    assert not keys(fit)&keys(val)
    def data(n):return tuple(read(p) for p in pair(n))
    tr=[data(n) for n in fit]
    va=[data(n) for n in val]
    sim=[(read(p),read(p.parents[1]/'Normal'/p.name)) for p in sorted((ROOT/'data/sim/Train/Low').glob('*.png'))]
    assert len(sim)==200
    def means(pool):return torch.stack([v.sum() for u,v in pool]).cpu().numpy()/np.array([v.numel()*255 for u,v in pool])
    q=np.quantile(means(tr),[1/3,2/3])
    tier=np.searchsorted(q,means(va))
    assert list(np.bincount(tier))==[23,20,25]
    print('Data OK',len(tr),len(va),len(sim),q,flush=True)
    return tr,va,sim,val,tier,q
@torch.no_grad()
def build_cache(b,va):
    ans=[]
    for i in range(0,len(va),2):
        x,y=(torch.cat(z).float()/255 for z in zip(*va[i:i+2]))
        t=b(x)
        assert torch.equal(t[-1],(b.mapping(t[1])+t[2]).clamp(0,1))
        ans.append((t,y))
    print('validation cached',len(ans),'GPU allocated GB',torch.cuda.memory_allocated()/1e9,flush=True)
    return ans
@torch.no_grad()
def validation(models,cache,lp,names,tier,step,r0=None):
    rec=[]
    for t,y in cache:
        out=torch.cat([m(t) for m in models])
        if step==0:assert torch.equal(out,t[-1].repeat(len(models),1,1,1))
        target=y.repeat(len(models),1,1,1)
        e=out-target
        vals=torch.stack([-10*mean(e.square()).log10(),torch.cat([lp.net(o,y).reshape(-1) for o in out.split(len(y))]),mean(e),mean(e.abs())],1)
        rec.append(vals.view(len(models),len(y),4))
    arr=torch.cat(rec,1).cpu().numpy()
    assert np.isfinite(arr).all()
    if r0 is None:r0=arr[0,:,0]
    rows=[]
    for m,vals in zip(models,arr):
        a=pd.DataFrame(vals,columns=['psnr','lpips','bias','mae'])
        a['image']=names
        a['group']=m.k
        a['step']=step
        a['tier']=tier
        a['delta']=a.psnr-r0
        rows.append(a)
    return pd.concat(rows,ignore_index=True)
def summarize(df):
    group=df.groupby(['group','step'])
    summary=group[['psnr','lpips','bias','mae','delta']].mean()
    bins=df.groupby(['group','step','tier']).delta.mean().unstack().set_axis(['dark','mid','bright'],axis=1)
    return summary.join(bins).assign(worst=bins.min(axis=1)).reset_index()
def selection(s):
    picks={}
    for k,df in s.groupby('group'):
        picks[k]={}
        for rule,target in [('mean','psnr'),('robust','worst')]:
            row=df.sort_values([target,'lpips','step'],ascending=[False,True,True]).iloc[0]
            picks[k][rule]=int(row.step)
    return picks

def fit(seed,b,lp,tr,sim,cache,names,tier,ref):
    folder=D/f's{seed}'
    folder.mkdir(exist_ok=True)
    if (folder/'selection.json').exists():
        print('completed earlier',seed)
        return
    models=[Branch(k,b,seed) for k in RUNS]
    assert len(set(p.data_ptr() for m in models for p in m.parameters()))==sum(len(list(m.parameters())) for m in models)
    opt=[torch.optim.AdamW(m.parameters(),lr=C['lr'],weight_decay=1e-4) for m in models]
    sched=[torch.optim.lr_scheduler.CosineAnnealingLR(o,C['steps'],eta_min=1e-6) for o in opt]
    print('seed',seed,'trainable',[(m.k,sum(p.numel() for p in m.parameters())) for m in models],flush=True)
    records=[]
    t0=time.monotonic()
    random.seed(seed)
    torch.manual_seed(seed)
    with (folder/'loss.csv').open('w') as fp:
        w=csv.writer(fp)
        w.writerow('step group lr loss charbonnier fft lpips grad seconds'.split())
        for i in range(C['steps']+1):
            if i:
                x,y=batch(tr,b=C['batch'],s=C['patch'])
                if i%2==0:
                    u,v=batch(sim,b=1,s=C['patch'])
                    x[:1],y[:1]=u,v
                x,y=x.float()/255,y.float()/255
                t=b(x)
                out=torch.cat([m(t) for m in models])
                tgt=y.repeat(len(models),1,1,1)
                err=out-tgt
                def groups(z):return z.reshape(len(models),-1).mean(1)
                ch=groups((err.square()+1e-6).sqrt())
                fft=groups(torch.fft.rfft2(err,norm='ortho').abs())
                perc=torch.stack([lp(o,y).mean() for o in out.split(len(y))])
                loss=ch+C['fft']*fft+C['perceptual']*perc
                if i==1:
                    assert perc.requires_grad and torch.isfinite(loss).all()
                    assert torch.allclose(loss,loss[0].expand_as(loss),atol=1e-6)
                    print('LPIPS batch check',float(perc[0]),float(lp.net(out[:4],y).mean()),float(lp.net(out,tgt)[:4].mean()))
                    assert torch.allclose(perc[0],lp.net(out[:4],y).mean(),atol=1e-6)
                for o in opt:o.zero_grad(set_to_none=True)
                loss.sum().backward()
                norms=torch.stack([nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True) for m in models])
                if i==1:assert (norms>0).all() and all(p.grad is None for p in b.parameters())
                lr=opt[0].param_groups[0]['lr']
                for o,s in zip(opt,sched):
                    o.step()
                    s.step()
                vals=torch.stack([loss.detach(),ch.detach(),fft.detach(),perc.detach(),norms],dim=1).tolist()
                for k,value in zip(RUNS,vals):w.writerow([i,k,lr,*value,time.monotonic()-t0])
                if i%20==0:fp.flush()
                if i%100==0:print('step',seed,i,'loss',np.asarray(vals)[:,0].round(5),'elapsed',round(time.monotonic()-t0,1),flush=True)
            if i%C['validate_every']==0:
                for m in models:
                    torch.save(m.state_dict(),folder/f'{m.k}_{i}.pt')
                a=validation(models,cache,lp,names,tier,i,ref)
                records.append(a)
                df=pd.concat(records,ignore_index=True)
                df.to_csv(folder/'validation.csv',index=False)
                s=summarize(df)
                s.to_csv(folder/'summary.csv',index=False)
                print(s.loc[s.step.eq(i),['group','step','psnr','lpips','dark','mid','bright','worst']].round(6).to_string(index=False),flush=True)
    assert len(df)==4*68*5 and np.isfinite(df.psnr).all()
    picked=selection(s)
    tmp=folder/'selection.tmp'
    tmp.write_text(json.dumps(picked,indent=2))
    tmp.replace(folder/'selection.json')
    print('SELECTED',seed,picked,'seconds',time.monotonic()-t0,flush=True)
def main():
    torch.set_num_threads(4)
    print('START',time.asctime(),torch.__version__,torch.cuda.get_device_name(),flush=True)
    tr,va,sim,names,tier,q=prepare()
    b=Frozen()
    lp=pyiqa.create_metric('lpips',device='cuda',as_loss=True).eval().requires_grad_(False)
    cache=build_cache(b,va)
    r=validation([Branch('R0',b,42)],cache,lp,names,tier,0)
    assert abs(r.psnr.mean()-23.342012)<.002
    print('R0',summarize(r).to_string(index=False),flush=True)
    r.to_csv(D/'r0.csv',index=False)
    meta={'thresholds':q.tolist(),'base_sha256':sha(BASE),'manifest':sha(D/'manifest.csv'),'torch':str(torch.__version__),'gpu':torch.cuda.get_device_name(),'code':sha(D/'runner.py'),'head':sha(D/'head.py'),'protocol':sha(D/'protocol.yml')}
    if (D/'meta.json').exists():assert meta==json.loads((D/'meta.json').read_text())
    (D/'meta.json').write_text(json.dumps(meta,indent=2))
    for seed in C['seeds']:fit(seed,b,lp,tr,sim,cache,names,tier,r.psnr.to_numpy())
    assert sha(BASE)==meta['base_sha256']
    print('TRAINING COMPLETE',time.asctime(),flush=True)
if __name__=='__main__':main()
