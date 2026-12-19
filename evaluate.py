import torch, numpy as np, csv, time
from PIL import Image
from pathlib import Path
from skimage.metrics import structural_similarity
from core import baseline
def load(f):
    return torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2,0,1).float().unsqueeze(0).cuda()/255
def rgb(x):
    return x[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
def metrics(x,y):
    mse=((x.astype(float)-y)**2).mean()
    return float(10*np.log10(255**2/max(1e-10,mse))),structural_similarity(x,y,channel_axis=2,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False)
@torch.no_grad()
def predict(net,x):
    h,w=x.shape[-2:]
    xp=torch.nn.functional.pad(x,(0,-w%8,0,-h%8),mode="reflect")
    return net(xp)[:,:,:h,:w]
if __name__=="__main__":
    model=baseline().cuda().eval()
    test=Path("data/real/Test")
    for _ in range(100):
        files=sorted((test/"Input").glob("*.png"))
        if len(files)==len(list((test/"GT").glob("*.png")))==100: break
        time.sleep(8)
    assert len(files)==100
    results=[]
    with open("results/official.csv","w") as fp:
        writer=csv.writer(fp)
        writer.writerow(["image","input_psnr","input_ssim","psnr","ssim"])
        for i,f in enumerate(files):
            x=load(f)
            gt=rgb(load(test/"GT"/f.name))
            y=rgb(predict(model,x))
            vals=metrics(rgb(x),gt)+metrics(y,gt)
            results.append(vals)
            writer.writerow([f.name,*vals])
            if i%10==0: print(i,f.name,x.shape,vals)
    print("mean",np.mean(results,axis=0))
