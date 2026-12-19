"""Prespecified date groups. Do not select detector using test labels."""
from pathlib import Path
import hashlib,yaml,sys,time,collections
import xml.etree.ElementTree as ET
from PIL import Image
root=Path("data/detection2").resolve()
def config(folder,split):
    f=root/(folder+".yaml")
    d={"path":str(root),"train":"images/train","val":"images/val","test":"images/"+split,"names":["no-helmet","helmet"]}
    f.write_text(yaml.safe_dump(d))
    return str(f)
def prep():
    counts=collections.Counter()
    seen=set()
    groups={"18":"train","20":"train","22":"val","23":"test"}
    for p in sorted(Path("data/Helmet").glob("*.jpg")):
        if p.name.startswith("MHDD_"):
            block=int(p.stem.split("_")[1])//100
            split={1:"val",3:"test"}.get(block%5,"train")
        elif p.name.startswith("2019-11-"):
            split=groups[p.name[8:10]]
        else: continue
        if not p.with_suffix(".xml").exists(): continue
        xml=ET.parse(p.with_suffix(".xml"))
        w,h=Image.open(p).size
        boxes=[]
        for o in xml.findall("object"):
            name=o.findtext("name")
            if name not in ["helmet","no-helmet"]: continue
            box=o.find("bndbox")
            x,y,r,b=[max(0,min(float(box.findtext(k)),limit)) for k,limit in zip(("xmin","ymin","xmax","ymax"),(w,h,w,h))]
            if r<=x or b<=y: continue
            boxes.append("%d %.7f %.7f %.7f %.7f"%(name=="helmet",(x+r)/2/w,(y+b)/2/h,(r-x)/w,(b-y)/h))
        if not boxes: continue
        sig=hashlib.sha256(p.read_bytes()).digest()
        if sig in seen: continue
        seen.add(sig)
        for t in ("images","labels"): (root/t/split).mkdir(parents=True,exist_ok=True)
        img=root/"images"/split/p.name
        if not img.exists(): img.hardlink_to(p.resolve())
        (root/"labels"/split/(p.stem+".txt")).write_text("\n".join(boxes)+"\n")
        counts[split]+=1
        counts[split+"_boxes"]+=len(boxes)
    print(counts)
    config("raw","test")
def train():
    from ultralytics import YOLO
    model=YOLO("sources/yolov8n.pt")
    model.train(data=str(root/"raw.yaml"),epochs=8,batch=12,imgsz=480,seed=42,device=0,workers=2,amp=False,plots=False,project=str(Path("results").resolve()),name="helmet2",exist_ok=True,close_mosaic=3,verbose=False)
    print("DETECTOR COMPLETE")
if __name__=="__main__":
    prep()
    if "train" in sys.argv: train()
