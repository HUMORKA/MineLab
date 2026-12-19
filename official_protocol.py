"""Evaluate the upstream floating-point PSNR and SSIM (no GT scaling)."""
from benchmark import paired
from core import baseline
from evaluate import rgb
from pathlib import Path
import torch, csv, sys, numpy as np
sys.path.append("RetinexMamba/Enhancement")
from utils import PSNR,calculate_ssim
@torch.inference_mode()
def check():
    with open("docs/reproduction.csv","w") as stream:
        writer=csv.writer(stream)
        writer.writerow(["Set","N","Paper dB","FP32 dB","Abs. diff","SSIM"])
        for ds,ck,ref in [('real','LOL_v2_real',22.453),('v1','LOL_v1',24.025),('syn','LOL_v2_synthetic',25.887)]:
            net=baseline(ck).cuda().eval()
            rows=[]
            for name,x,y in paired(ds):
                h,w=x.shape[-2:]
                z=net(torch.nn.functional.pad(x,(0,-w%4,0,-h%4),mode='reflect'))[:,:,:h,:w].clamp(0,1)
                rows.append([name,PSNR(y.astype(np.float32)/255,z[0].permute(1,2,0).cpu().numpy()),calculate_ssim(y,rgb(z))])
            with open("results/float_"+ds+".csv","w") as f:
                q=csv.writer(f)
                q.writerow(["image","psnr","ssim"])
                q.writerows(rows)
            p,s=np.mean([r[1:] for r in rows],axis=0)
            print(ds,p,s,abs(p-ref))
            writer.writerow([ds,len(rows),ref,round(p,5),round(abs(p-ref),5),round(s,5)])
            assert abs(p-ref)<.2
if __name__=="__main__":check()
