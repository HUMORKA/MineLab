"""Controlled adaptation of one public checkpoint. Run from the project root."""
import csv, time, math, yaml
from paired import *
from core import baseline
from evaluate import predict
from rm_arch.MineRetinexMamba_arch import MineRetinexMamba
def build(v):
    return MineRetinexMamba(v,baseline()).cuda()
def restore(v):
    m=build("B" if v=="Full" else v)
    m.load_state_dict(torch.load("results/"+v+".pt",map_location="cpu",weights_only=True))
    return m.eval()
@torch.no_grad()
def validation(m,pool):
    m.eval()
    scores=[-10*((predict(m,x).clamp(0,1)-y)**2).mean().log10() for x,y in pool]
    m.train()
    return torch.stack(scores).mean().item()
def fit(v,pool,opt):
    seed=opt["seed"]
    torch.manual_seed(seed)
    m=build(v)
    params=[p for p in m.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=opt["lr"],weight_decay=1e-4)
    steps=opt["steps"]
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=1e-5)
    random.seed(seed)
    torch.manual_seed(seed)
    best=-1
    start=time.time()
    print(v,"trainable",sum(p.numel() for p in params))
    with open("results/"+v+".csv","w") as out:
        log=csv.writer(out)
        log.writerow(["step","loss","val_psnr","sec"])
        for step in range(1,steps+1):
            x,y=batch(pool[:64],opt["batch"],opt["patch"])
            x=torch.cat([degrade(y[:1]),x[1:]])
            pred=m(x)
            d=pred-y
            loss=(d.square()+1e-6).sqrt().mean()+.05*torch.fft.rfft2(d,norm="ortho").abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            sched.step()
            val=None
            if step%opt["check"]==0 or step==steps:
                val=validation(m,pool[64:])
                if val>best:
                    best=val
                    torch.save(m.state_dict(),"results/"+v+".pt")
                print(v,step,"loss %.5f val %.4f best %.4f sec %.1f"%(loss.item(),val,best,time.time()-start))
            log.writerow([step,loss.item(),val,time.time()-start])
            if step%10==0: out.flush()
if __name__=="__main__":
    opts=yaml.safe_load(open("configs/train.yml"))
    pool=split()
    for variant in ("Control","A","B"):
        fit(variant,pool,opts)
    print("STAGE1 COMPLETE")
