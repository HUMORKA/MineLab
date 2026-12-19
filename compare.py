"""Additional independent test-time baselines. No target-based scaling."""
from extra import cases, rgb, metrics, load, Path, torch, np, csv
import pyiqa, cv2
import torch.nn.functional as F
import pandas as pd
def tensor(im):
    return torch.from_numpy(im.copy()).permute(2,0,1)[None].cuda().float()/255
def weights(name):
    return torch.load('sources/methods/'+name,weights_only=True,map_location='cuda')
def conv(x,w,name):
    return F.conv2d(x,w[name+'.weight'],w[name+'.bias'],padding=1)
def zero(x,w):
    layers=[]
    for i in range(1,8):
        z=x if i==1 else layers[-1]
        if i>=5:z=torch.cat([layers[7-i],z],1)
        h=conv(z,w,'e_conv'+str(i))
        layers.append(F.relu(h))
    for a in h.tanh().chunk(8,1):x=x+a*(x.square()-x)
    return x
def sci(x,w):
    h=F.relu(conv(x,w,'enhance.in_conv.0'))
    t=conv(h,w,'enhance.conv.0')
    t=F.batch_norm(t,*(w['enhance.conv.1.'+k] for k in ['running_mean','running_var','weight','bias']),training=False)
    light=conv(h+F.relu(t),w,'enhance.out_conv.0').sigmoid()
    return (x/(light+x).clamp(1e-4,1)).clamp(0,1)
def equalize(x,local):
    a=cv2.cvtColor(rgb(x),cv2.COLOR_RGB2YCrCb)
    a[:,:,0]=(cv2.createCLAHE(2.,(8,8)).apply if local else cv2.equalizeHist)(a[:,:,0])
    return tensor(cv2.cvtColor(a,cv2.COLOR_YCrCb2RGB))
@torch.no_grad()
def compare():
    lp=pyiqa.create_metric('lpips',device='cuda')
    dce=weights('Li-Chongyi-Epoch99.pth')
    sc=weights('vis-opt-group-medium.pt')
    for ds in ('real','v1','syn'):
        samples=cases(ds)
        values=[]
        for k,fun in [('HE',lambda x:equalize(x,False)),('CLAHE',lambda x:equalize(x,True)),('Zero-DCE',lambda x:zero(x,dce)),('SCI',lambda x:sci(x,sc))]:
            rows=[]
            for name,x,y in samples:
                z=rgb(fun(x))
                rows.append([name,*metrics(z,y),lp(tensor(z),tensor(y)).item()])
            df=pd.DataFrame(rows,columns=['image','psnr','ssim','lpips'])
            assert np.isfinite(df.iloc[:,1:]).all().all()
            df.to_csv(f'results/{ds}/{k}.csv',index=False)
            values.append([k,*df.iloc[:,1:].mean().tolist()])
            print(ds,values[-1],flush=True)
        cols=['Method','psnr','ssim','lpips']
        prev=pd.read_csv(f'docs/{ds}.csv')[cols]
        df=pd.concat([prev[prev.Method.isin(['Raw','Gamma'])],pd.DataFrame(values,columns=cols),prev[prev.Method.isin(['Official','Full','Blend'])]])
        assert len(df)==9
        df.to_csv(f'docs/compare_{ds}.csv',index=False,float_format='%.4f')
if __name__=='__main__':compare()
