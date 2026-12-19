"""Evaluate all branches with one frozen detector, same 480 px long edge."""
from mixed import root,config
from calibrate import *
from ultralytics import YOLO
from PIL import Image
from collections import defaultdict
import json
@torch.inference_mode()
def run(expanded=False):
    if expanded:
        from expanded import saved
        models={"Expanded42":saved("expanded42")}
    else:
        models={k:technique(k) for k in ('Control','A','B')}
    groups=defaultdict(list)
    labels=tuple(models)
    for k in labels:
        for d in ("images","labels"): (root/d/k).mkdir(exist_ok=True)
        config(k,k)
    for f in sorted((root/"images/test").glob("*.jpg")):
        im=Image.open(f)
        w,h=im.size
        w,h=[round(x*480/max(w,h)) for x in (w,h)]
        groups[(w,h)].append(f)
    n=0
    for (w,h),fs in groups.items():
        for idx in range(0,len(fs),2 if expanded else 3):
            paths=fs[idx:idx+(2 if expanded else 3)]
            if all((root/"images"/k/(f.stem+".png")).exists() for f in paths for k in labels):continue
            x=torch.cat([F.interpolate(load(f),(h,w),mode="bilinear",align_corners=False) for f in paths])
            for k,net in models.items():
                z=predict(net,x).clamp(0,1)
                for p,t in zip(paths,z):
                    txt=root/"labels"/k/(p.stem+".txt")
                    if not txt.exists(): txt.hardlink_to(root/"labels/test"/txt.name)
                    Image.fromarray(rgb(t[None])).save(root/"images"/k/(p.stem+".png"),compress_level=1)
            n+=len(paths)
            if n%40<3:print("prepared",n)
    del models,net
    torch.cuda.empty_cache()
    report={}
    for k in labels:
        detector=YOLO("results/helmet2/weights/best.pt")
        scores=detector.val(data=str(root/(k+".yaml")),split="test",device=0,imgsz=480,batch=8,workers=0,plots=False,verbose=False,project="results/detect_test",name=k,exist_ok=True)
        report[k]=dict(mAP50=scores.box.map50,mAP=scores.box.map,recall=scores.box.mr,per_class=scores.box.maps.tolist())
        print(k,report[k])
        Path("results/expanded_detection.json" if expanded else "results/ablate_detect.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    import sys
    run("--expanded" in sys.argv)
