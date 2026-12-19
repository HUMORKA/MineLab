"""Exploratory, in-memory interventions on internal validation. Never use test labels."""
import csv, sys, torch, numpy as np, pandas as pd
from pathlib import Path
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from expanded import saved,src
from evaluate import load,predict
@torch.inference_mode()
def validate():
    split=pd.read_csv('results/expanded/manifest.csv')
    train=split.query("subset=='fit'").image.tolist()[:64]
    val=split.query("subset=='validation'").image.tolist()
    assert len(val)==68 and len(train)==64 and not set(train)&set(val)
    net=saved('expanded42')
    ref=saved('official')
    def batch(files):
        for i in range(0,len(files),2):
            ps=files[i:i+2]
            x=torch.cat([load(src/'Train/Low'/f) for f in ps])
            y=torch.cat([load(src/'Train/Normal'/f.replace('low','normal')) for f in ps])
            yield ps,x,y
    errors=[]
    for ps,x,y in batch(train):
        pred=predict(net,x).clamp(0,1)
        errors.extend((pred-y).mean((1,2,3)).cpu().tolist())
    shift=float(np.mean(errors))
    print('fixed offset learned from 64 fit pairs',shift,flush=True)
    (folder/'offset.txt').write_text(str(shift))
    rec=[]
    def add(name,ps,z,y):
        err=z.clamp(0,1)-y
        bias=err.mean((1,2,3))
        mse=err.square().mean((1,2,3))
        for p,b,m in zip(ps,bias.cpu().numpy(),mse.cpu().numpy()):
            rec.append([p,name,float(b),float(m),-10*np.log10(float(m))])
    no_mapping=saved('expanded42')
    no_mapping.base.body[0].denoiser.mapping.load_state_dict(ref.body[0].denoiser.mapping.state_dict())
    no_wave=saved('expanded42')
    no_wave.base.body[0].denoiser.bottleneck.scale.zero_()
    for i,(ps,x,y) in enumerate(batch(val)):
        z=predict(net,x).clamp(0,1)
        add('Expanded42',ps,z,y)
        add('FixedOffset',ps,z-shift,y)
        add('Official',ps,predict(ref,x),y)
        add('RestoreMapping',ps,predict(no_mapping,x),y)
        add('NoWave',ps,predict(no_wave,x),y)
        add('NoExposure',ps,predict(net.base,x),y)
        if i%8==0:print('validation',i*2+len(ps),flush=True)
    df=pd.DataFrame(rec,columns=['image','model','bias','mse','psnr'])
    df.to_csv(folder/'validation.csv',index=False)
    a=df.groupby('model')[['bias','psnr','mse']].mean()
    a['abs_mean_error']=df.bias.abs().groupby(df.model).mean()
    b=df.pivot(columns='model',index='image',values='psnr')
    d=b.subtract(b.Expanded42,axis=0)
    a['wins_vs_42']=d.gt(0).sum()
    a['d_psnr']=d.mean()
    a.to_csv(folder/'validation_summary.csv')
    print(a.to_string())
    assert abs(a.psnr['Expanded42']-23.64819)<0.002 and abs(a.psnr['Official']-23.34196)<0.002
    print('DONE')
if __name__=='__main__':validate()
