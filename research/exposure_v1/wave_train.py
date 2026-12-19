"""R7: matched R3 retraining with a zero-start wavelet residual, three seeds."""
from runner import *
from rm_arch.MineRetinexMamba_arch import WaveletSS2D
from paired_eval import files,summarize_test
from evaluate import rgb,metrics
from concurrent.futures import ThreadPoolExecutor
P=D/'r7'
class Wave(nn.Module):
    def __init__(self,seed):
        super().__init__()
        self.base=baseline().eval().requires_grad_(False)
        torch.manual_seed(seed)
        self.head=ExposureResidual(local=True)
        m=self.base.body[0].denoiser
        m.bottleneck=WaveletSS2D(m.bottleneck)
        with torch.no_grad():m.bottleneck.scale.zero_()
        self.cuda()
    def forward(self,x):
        h,w=x.shape[-2:]
        z=self.base(F.pad(x,(0,-w%8,0,-h%8),mode='reflect'))
        return self.head(x,z[:,:,:h,:w])
    def pack(self):return {k:v.detach().cpu() for k,v in self.named_parameters() if v.requires_grad}
    def unpack(self,state):
        assert set(state)==set(self.pack())
        self.load_state_dict(state,strict=False)
        return self
@torch.no_grad()
def val(m,va,names,tier,step,ref,lp):
    rows=[]
    for j in range(0,len(va),2):
        x,y=(torch.cat(z).float()/255 for z in zip(*va[j:j+2]))
        z=m(x)
        e=z-y
        vals=torch.stack([-10*mean(e.square()).log10(),lp.net(z,y).reshape(-1),mean(e),mean(e.abs())],1)
        rows.append(vals)
    a=pd.DataFrame(torch.cat(rows).cpu().numpy(),columns=['psnr','lpips','bias','mae'])
    a['image']=names
    a['group']='R7'
    a['step']=step
    a['tier']=tier
    a['delta']=a.psnr-ref
    if step==0:
        assert abs(a.delta).max()<.00005,abs(a.delta).max()
        a['delta']=0.
    return a
def one(seed,tr,va,sim,names,tier,lp):
    f=P/f's{seed}'
    f.mkdir(exist_ok=True)
    if (f/'selection.json').exists():return
    m=Wave(seed)
    ref=pd.read_csv(D/'r0.csv').set_index('image').loc[names].psnr.to_numpy()
    params=[p for p in m.parameters() if p.requires_grad]
    print('seed',seed,'learned',sum(p.numel() for p in params),'weight tensors',len(params),time.asctime())
    opt=torch.optim.AdamW(params,lr=C['lr'],weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1200,eta_min=1e-6)
    random.seed(seed)
    torch.manual_seed(seed)
    scale=m.base.body[0].denoiser.bottleneck.scale
    records=[]
    earlier=pd.read_csv(D/f's{seed}/loss.csv').query("group=='R3'").iloc[0]
    with (f/'loss.csv').open('w') as fp:
        w=csv.writer(fp)
        w.writerow(['step','loss','charbonnier','fft','lpips','grad','scale'])
        for i in range(1201):
            if i:
                x,y=batch(tr,b=4,s=128)
                if i%2==0:
                    u,v=batch(sim,b=1,s=128)
                    x[:1],y[:1]=u,v
                x,y=x.float()/255,y.float()/255
                z=m(x)
                e=z-y
                ch=(e.square()+1e-6).sqrt().mean()
                fft=torch.fft.rfft2(e,norm='ortho').abs().mean()
                p=lp(z,y)
                loss=ch+.05*fft+.02*p
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if i==1:
                    print('paired initial loss',float(loss),float(earlier.loss),'scale grad',float(scale.grad))
                    assert abs(float(loss)-earlier.loss)<1e-5 and scale.grad.abs()>0
                opt.step()
                sched.step()
                w.writerow([i,float(loss),float(ch),float(fft),float(p),float(grad),float(scale)])
                if i%100==0:
                    fp.flush()
                    print('R7',seed,i,'scale',float(scale),time.asctime(),flush=True)
            if i%300==0:
                torch.save(m.pack(),f/f'R7_{i}.pt')
                records.append(val(m,va,names,tier,i,ref,lp))
                df=pd.concat(records,ignore_index=True)
                df.to_csv(f/'validation.csv',index=False)
                s=summarize(df)
                s.to_csv(f/'summary.csv',index=False)
                print(s.tail(1).round(6).to_string(index=False),flush=True)
    assert len(df)==340 and np.isfinite(df.psnr).all()
    (f/'selection.json').write_text(json.dumps(selection(s),indent=2))
def fit():
    tr,va,sim,names,tier,q=prepare()
    lp=pyiqa.create_metric('lpips',device='cuda',as_loss=True).eval().requires_grad_(False)
    for seed in C['seeds']:one(seed,tr,va,sim,names,tier,lp)
    print('R7 TRAINING COMPLETE',time.asctime())
@torch.no_grad()
def test():
    lp=pyiqa.create_metric('lpips',device='cuda').eval().requires_grad_(False)
    picks=[]
    models={}
    for seed in C['seeds']:
        f=P/f's{seed}'
        s=pd.read_csv(f/'summary.csv')
        sel=json.loads((f/'selection.json').read_text())['R7']
        for rule,i in sel.items():
            k=f'R7_{seed}_{i}' if i else 'R0'
            a=s[s.step.eq(i)].iloc[0]
            ck=f/f'R7_{i}.pt'
            if i and k not in models:
                models[k]=Wave(seed).unpack(torch.load(ck,weights_only=True,map_location='cpu')).eval()
            picks.append(['R7',seed,rule,i,k,a.psnr,a.lpips,a.dark,a.mid,a.bright,a.worst,sha(ck)])
    ch=pd.DataFrame(picks,columns='group seed rule step model val_psnr val_lpips dark mid bright worst sha256'.split())
    ch.to_csv(P/'picks.csv',index=False)
    print(ch.iloc[:,:6].to_string(index=False))
    for ds in ['real','sim']:
        r=pd.read_csv(D/f'{ds}_scores.csv').query("model=='R0'")
        with ThreadPoolExecutor(4) as pool:
            buf=[]
            for j,(xfile,yfile) in enumerate(files(ds)):
                x=read(xfile).float()/255
                y=read(yfile).float()/255
                target=rgb(y)
                for k,m in models.items():
                    pred=(m(x)*255).round()/255
                    im=rgb(pred)
                    buf.append((k,xfile.name,pool.submit(metrics,im,target),float(lp(pred,y)),(im.mean()-target.mean())/255,im.mean()/255,target.mean()/255))
                if j%25==24:print(ds,j+1,time.asctime())
            vals=pd.DataFrame([[k,n,*f.result(),p,b,a,g] for k,n,f,p,b,a,g in buf],columns=r.columns)
        allrows=pd.concat([r,vals],ignore_index=True)
        allrows.to_csv(P/f'{ds}_scores.csv',index=False)
        summarize_test(ds,allrows,ch,P)
    print('R7 EVALUATION COMPLETE',time.asctime())
if __name__=='__main__':
    torch.set_num_threads(4)
    fit()
    torch.cuda.empty_cache()
    test()
