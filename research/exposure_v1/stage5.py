"""Controlled R5 follow-up. Use the R3 local adapter in all arms."""
from runner import *
from runner import D as MAIN
import paired_eval as pe
from concurrent.futures import ThreadPoolExecutor
import os
FIVE=MAIN/'r5'
ARMS=['R5a','R5b','R5c','R5d','R5e']
class Local(Branch):
    def __init__(self,k,b,seed):
        super().__init__('R3',b,seed)
        self.k=k
    def forward(self,t):
        out=super().forward(t)
        if self.k!='R5e':return out
        x,_,_,orig=t
        peak=torch.maximum(x.amax(1,True),orig.amax(1,True))
        gate=1.-.95*torch.sigmoid(20*(peak-.85))
        dc=mean(out-orig)/mean(gate).clamp_min(.05)
        return (out-dc[:,None,None,None]*gate).clamp(0,1)
@torch.no_grad()
def simulate(sim):
    torch.manual_seed(317)
    def quant(x):return x.clamp(0,1).mul(255).round().byte()
    def linear(x):return torch.where(x<=.04045,x/12.92,((x+.055)/1.055).pow(2.4))
    def srgb(x):
        x=x.clamp(0,1)
        return torch.where(x<=.0031308,12.92*x,1.055*x.pow(1/2.4)-.055)
    a=[]; b=[]
    for _,target in sim:
        z=target.float()/255
        h,w=z.shape[-2:]
        def u(lo,hi):return torch.rand(1,1,1,1,device=z.device)*(hi-lo)+lo
        gridy,gridx=torch.meshgrid(torch.linspace(0,1,h,device=z.device),torch.linspace(0,1,w,device=z.device),indexing='ij')
        depth=F.interpolate(torch.rand(1,1,3,3,device=z.device),(h,w),mode='bicubic').clamp(0,1)
        trans=(-depth*u(.1,.65)).exp()
        spot=u(.01,.45)*(-((gridx-u(0,1))**2+(gridy-u(0,1))**2)/(2*u(.017,.10)**2)).exp()
        gains=torch.cat([u(.85,1.15),u(.96,1.04),u(.85,1.15)],1)
        clean=((linear(z)*trans+u(.02,.12)*(1-trans))*u(.015,.12)+spot)*gains
        clean=clean.clamp(0,1)
        noise=torch.randn_like(clean)
        k=u(.00008,.00045)
        read=u(.0002,.0015)
        def noisy(v):return (v+noise*(k*v+read.square()).sqrt()).clamp(0,1)
        a.append((quant(noisy(srgb(clean))),target))
        b.append((quant(srgb(noisy(clean))),target))
    assert len(a)==len(b)==200
    for label,pool in zip(['srgb','linear'],[a,b]):
        print(label,'mean',torch.stack([x.float().mean() for x,_ in pool]).mean().item()/255)
    return a,b
def batches(tr,sim,aa,bb,i,b):
    x,y=batch(tr,b=4,s=128)
    if i%2==0:
        state=random.getstate()
        u,v=batch(sim,b=1,s=128)
        others=[]
        for pool in (aa,bb):
            random.setstate(state)
            a,c=batch(pool,b=1,s=128)
            assert torch.equal(v,c)
            others.append(a)
        x=torch.cat([x,u,*others])
        y=torch.cat([y,v,v,v])
    x,y=x.float()/255,y.float()/255
    t=b(x)
    def branch(j):
        if i%2: return t,y
        def piece(q):return torch.cat([q[j:j+1],q[1:4]])
        return tuple(map(piece,t)),piece(y)
    zero=branch(0)
    old=branch(4)
    return [zero,branch(5),branch(6),old,old]
def fit5(seed,b,lp,tr,sim,aa,bb,cache,names,tier,ref):
    sub=FIVE/f's{seed}'
    sub.mkdir(parents=True,exist_ok=True)
    if (sub/'selection.json').exists():return
    models=[Local(k,b,seed) for k in ARMS]
    opts=[torch.optim.AdamW(m.parameters(),lr=C['lr'],weight_decay=1e-4) for m in models]
    sched=[torch.optim.lr_scheduler.CosineAnnealingLR(o,C['steps'],eta_min=1e-6) for o in opts]
    records=[]
    random.seed(seed)
    torch.manual_seed(seed)
    t0=time.monotonic()
    with (sub/'loss.csv').open('w') as fp:
        w=csv.writer(fp)
        w.writerow('step group loss charbonnier fft lpips means grad'.split())
        for i in range(C['steps']+1):
            if i:
                cases=batches(tr,sim,aa,bb,i,b)
                out=torch.cat([m(t) for m,(t,_) in zip(models,cases)])
                tgt=torch.cat([y for t,y in cases])
                err=out-tgt
                def groups(z):return z.reshape(len(models),-1).mean(1)
                ch=groups((err.square()+1e-6).sqrt())
                fft=groups(torch.fft.rfft2(err,norm='ortho').abs())
                perc=torch.stack([lp(o,y) for o,y in zip(out.chunk(len(models)),tgt.chunk(len(models)))])
                window=sum(groups(F.avg_pool2d(err.mean(1,True),k).abs()) for k in [16,64])/2
                coeff=err.new_tensor([0,0,0,.25,0])
                loss=ch+.05*fft+.02*perc+coeff*window
                for opt in opts:opt.zero_grad(set_to_none=True)
                loss.sum().backward()
                norms=torch.stack([nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True) for m in models])
                if i==1:assert (norms>0).all() and torch.isfinite(loss).all()
                for opt,s in zip(opts,sched):
                    opt.step()
                    s.step()
                for k,row in zip(ARMS,torch.stack([loss.detach(),ch.detach(),fft.detach(),perc.detach(),window.detach(),norms],dim=1).tolist()):
                    w.writerow([i,k,*row])
                if i%20==0:fp.flush()
                if i%100==0:print('R5',seed,i,round(time.monotonic()-t0,1),'seconds',flush=True)
            if i%C['validate_every']==0:
                for m in models:torch.save(m.state_dict(),sub/f'{m.k}_{i}.pt')
                a=validation(models,cache,lp,names,tier,i,ref)
                records.append(a)
                df=pd.concat(records,ignore_index=True)
                df.to_csv(sub/'validation.csv',index=False)
                s=summarize(df)
                s.to_csv(sub/'summary.csv',index=False)
                print(s.loc[s.step.eq(i),['group','step','psnr','lpips','dark','mid','bright','worst']].round(6).to_string(index=False),flush=True)
    assert len(df)==5*68*5 and np.isfinite(df.psnr).all()
    picked=selection(s)
    (sub/'selection.json').write_text(json.dumps(picked,indent=2))
    print('SELECTED',seed,picked,flush=True)

def picked5(b):
    models={'R0':Branch('R0',b,42).eval()}
    rows=[]
    for seed in C['seeds']:
        sub=FIVE/f's{seed}'
        sel=json.loads((sub/'selection.json').read_text())
        summary=pd.read_csv(sub/'summary.csv')
        assert len(summary)==25 and selection(summary)==sel
        logs=pd.read_csv(sub/'loss.csv')
        assert len(logs)==6000 and logs.groupby('group').step.nunique().eq(1200).all()
        assert np.isfinite(logs.drop(columns='group')).all().all()
        for k in ARMS:
            for rule,i in sel[k].items():
                label=f'{k}_{seed}_{i}' if i else 'R0'
                if label not in models:
                    m=Local(k,b,seed)
                    m.load_state_dict(torch.load(sub/f'{k}_{i}.pt',weights_only=True,map_location='cpu'))
                    models[label]=m.eval()
                a=summary[summary.group.eq(k)&summary.step.eq(i)].iloc[0]
                rows.append([k,seed,rule,i,label,a.psnr,a.lpips,a.dark,a.mid,a.bright,a.worst,sha(sub/f'{k}_{i}.pt')])
    ch=pd.DataFrame(rows,columns='group seed rule step model val_psnr val_lpips dark mid bright worst sha256'.split())
    ch.to_csv(FIVE/'picks.csv',index=False)
    print(ch.iloc[:,:6].to_string(index=False))
    return models,ch
def train():
    tr,va,sim,names,tier,q=prepare()
    b=Frozen()
    lp=pyiqa.create_metric('lpips',device='cuda',as_loss=True).eval().requires_grad_(False)
    cache=build_cache(b,va)
    r=validation([Branch('R0',b,42)],cache,lp,names,tier,0)
    assert abs(r.psnr.mean()-23.342012)<.002
    aa,bb=simulate(sim)
    for seed in C['seeds']:fit5(seed,b,lp,tr,sim,aa,bb,cache,names,tier,r.psnr.to_numpy())
    print('R5 TRAINING COMPLETE',time.asctime(),flush=True)
def run_eval():
    torch.cuda.empty_cache()
    b=Frozen()
    models,picks=picked5(b)
    lp=pyiqa.create_metric('lpips',device='cuda').eval().requires_grad_(False)
    for ds in ['real','sim']:
        vals=pe.evaluate(ds,b,models,lp,FIVE)
        pe.summarize_test(ds,vals,picks,FIVE)
    print('R5 EVALUATION COMPLETE',time.asctime(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    if 'eval' not in sys.argv:train()
    run_eval()
