"""Independent extension. The final test is never used for early stopping."""
from train import build,validation,baseline,predict
from core import RetinexMamba
from evaluate import load,rgb,metrics
from paired import batch
from pathlib import Path
import csv, torch, random, numpy as np, yaml, json, hashlib, sys, time
from PIL import Image
import pyiqa
cfg=yaml.safe_load(Path("configs/expanded.yml").read_text())
src=Path("data/paired/LOLv2/Real_captured")
folder=Path("results/expanded")
folder.mkdir(parents=True,exist_ok=True)
def pool():
    paths=sorted((src/"Train/Low").glob("low*.png"))
    assert len(paths)==689
    random.Random(cfg["split_seed"]).shuffle(paths)
    hashes=lambda fs:{hashlib.sha256(f.read_bytes()).digest() for f in fs}
    assert not hashes(paths[:621])&hashes(paths[621:])
    assert not hashes(paths)&hashes((src/"Test/Low").glob("*.png"))
    (folder/"manifest.csv").write_text("image,subset\n"+"".join(f.name+(","+"fit" if i<621 else ",validation")+"\n" for i,f in enumerate(paths)))
    def byte(a):
        return torch.tensor(np.array(Image.open(a).convert('RGB')),device='cuda').permute(2,0,1)[None]
    data=[(byte(f),byte(src/"Train/Normal"/f.name.replace("low","normal"))) for f in paths]
    sim=[(byte(f),byte(f.parents[1]/"Normal"/f.name)) for f in sorted(Path('data/sim/Train/Low').glob('*.png'))]
    assert len(sim)==200
    return data[:621],[(x.float()/255,y.float()/255) for x,y in data[621:]],sim
def create(variant):
    if variant=="scratch":return RetinexMamba(n_feat=40,stage=1,num_blocks=[1,2,2]).cuda()
    if variant=="official":return baseline().eval().cuda()
    return build("B")
def saved(name):
    net=create(name)
    if name!="official":net.load_state_dict(torch.load(folder/(name+".pt"),weights_only=True,map_location='cpu'))
    return net.eval()
def fit(samples,name,seed,lp):
    real,val,sim=samples
    random.seed(seed)
    torch.manual_seed(seed)
    m=create(name)
    trainable=[p for p in m.parameters() if p.requires_grad]
    scratch=name=="scratch"
    lr=cfg['scratch_lr'] if scratch else cfg['lr']
    n=cfg['steps']
    opt=torch.optim.Adam(trainable,lr=lr) if scratch else torch.optim.AdamW(trainable,lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=1e-6)
    best=-1
    print(name,'trainable',sum(p.numel() for p in trainable))
    timer=time.monotonic()
    with (folder/(name+".csv")).open('w') as fp:
        w=csv.writer(fp)
        w.writerow(["step","loss","fft","perceptual","val_psnr","sec"])
        for i in range(n+1):
            loss=fft=perc=None
            if i:
                x,y=batch(real,b=cfg["batch"],s=cfg["patch"])
                if not scratch and i%2==0:
                    u,v=batch(sim,b=1,s=cfg["patch"])
                    x[:1],y[:1]=u,v
                x,y=x.float()/255,y.float()/255
                z=m(x)
                err=z-y
                if scratch:
                    loss=err.abs().mean()
                else:
                    fft=torch.fft.rfft2(err,norm="ortho").abs().mean()
                    perc=lp(z.clamp(0,1),y).mean()
                    assert perc.requires_grad
                    loss=(err.square()+1e-6).sqrt().mean()+cfg['fft']*fft+cfg['perceptual']*perc
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
                opt.step()
                sched.step()
            psnr=None
            if i%cfg['validate_every']==0:
                psnr=validation(m,val)
                if psnr>best:
                    torch.save(m.state_dict(),folder/(name+".pt"))
                    best=psnr
                print(name,i,'val %.5f best %.5f seconds %.2f'%(psnr,best,time.monotonic()-timer))
            w.writerow([i,*[float(t) if t is not None else '' for t in (loss,fft,perc,psnr)],time.monotonic()-timer])
            if i%10==0:fp.flush()
def test(names):
    from extra import cases
    lp=pyiqa.create_metric('lpips',device='cuda')
    for ds in ('real','sim'):
        samples=cases(ds)
        for name in names:
            net=saved(name)
            rows=[]
            with torch.inference_mode():
                for f,x,y in samples:
                    o=predict(net,x).clamp(0,1)
                    a=rgb(o)
                    b=torch.as_tensor(y.copy(),device="cuda").permute(2,0,1)[None].float()/255
                    rows.append([f,*metrics(a,y),lp((o*255).round()/255,b).item(),a.mean()/255])
            with (folder/(name+"_"+ds+".csv")).open("w") as fp:
                w=csv.writer(fp)
                w.writerow(["image","psnr","ssim","lpips","intensity"])
                w.writerows(rows)
            print(name,ds,np.mean([row[1:] for row in rows],axis=0))
            del net
if __name__=="__main__":
    mode=sys.argv[1]
    names=['expanded'+str(s) for s in cfg['seeds']]
    if mode=='test':test(['scratch',*names])
    elif mode=='train':
        sets=pool()
        v=validation(create('official'),sets[1])
        print("official validation",v)
        lp=pyiqa.create_metric('lpips',device='cuda',as_loss=True).eval().requires_grad_(False)
        for name,seed in zip(names,cfg['seeds']):fit(sets,name,seed,lp)
        fit(sets,"scratch",cfg["seeds"][0],lp)
    else:raise ValueError(mode)
