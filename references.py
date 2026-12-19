"""Check matching official checkpoints separately from the transfer table."""
from extra import *
import cv2
import thop
@torch.inference_mode()
def check():
    for ds,ck in [("v1","LOL_v1"),("syn","LOL_v2_synthetic"),("real","LOL_v2_real")]:
        model=baseline(ck).cuda().eval()
        scores=[]
        for name,x,gt in paired(ds):
            out=rgb(predict(model,x))
            factor=cv2.cvtColor(gt,cv2.COLOR_RGB2GRAY).mean()/max(.01,cv2.cvtColor(out,cv2.COLOR_RGB2GRAY).mean())
            adjusted=np.uint8(np.clip(out.astype(float)*factor,0,255).round())
            scores.append([*metrics(out,gt),*metrics(adjusted,gt)])
        print(ds,ck,len(scores),np.mean(scores,0))
        np.savetxt("results/ref_"+ds+".csv",scores,delimiter=",",header="psnr,ssim,adjusted_psnr,adjusted_ssim")
    for k in ["Official","Full"]:
        model=technique(k)
        x=torch.rand(1,3,256,256,device="cuda")
        macs,params=thop.profile(model,inputs=(x,),verbose=False)
        print("MAC counting excludes custom scans",k,macs/1e9)
if __name__=="__main__":check()
