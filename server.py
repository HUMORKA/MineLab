from fastapi import FastAPI,UploadFile,HTTPException
from fastapi.responses import FileResponse
from extra import *
import threading,base64,io,time
from functools import lru_cache
app=FastAPI(title="MineLab")
gate=threading.Lock()
@app.get("/")
def home():return FileResponse("app/index.html")
@app.get("/vue.js")
def vue():return FileResponse("app/vue.js")
@app.get("/sample")
def sample():return FileResponse("data/sim/Test/Low/004000.png")
@lru_cache(None)
def engine(k):
    if k=="Expanded42":
        from expanded import saved
        return saved("expanded42")
    if k=="detect":
        from ultralytics import YOLO
        return YOLO("results/helmet2/weights/best.pt")
    if k=="Blend": return load_mixer()
    if k in ("niqe","brisque"):
        import pyiqa
        return pyiqa.create_metric(k,device="cuda")
    return technique(k)
def encode(a):
    buf=io.BytesIO()
    Image.fromarray(a).save(buf,format="PNG",compress_level=1)
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
def scalar(a):
    v=a.squeeze().cpu().numpy()
    return encode(np.uint8(255*np.clip((v-v.min())/(v.max()-v.min()+1e-6),0,1)))
@app.post("/enhance")
@torch.inference_mode()
def enhance(file:UploadFile,model:str="Full",detect:bool=False,iq:bool=False):
    if model not in ("Full","Official","Blend","A","B","Expanded42"):raise HTTPException(422,"Unknown model")
    try:
        im=Image.open(file.file)
        if im.width*im.height>24000000 or min(im.size)<32:raise ValueError()
        im.thumbnail((960,640))
        raw=np.array(im.convert("RGB"))
    except Exception: raise HTTPException(400,"Invalid image size or format")
    with gate:
        x=torch.from_numpy(raw).cuda().permute(2,0,1)[None].float()/255
        net=engine(model)
        if model=="Blend": a,b=engine("Official"),engine("Full")
        torch.cuda.synchronize()
        start=time.perf_counter()
        if model=="Blend": y=net(x,(predict(a,x).clamp(0,1)*255).round()/255,(predict(b,x).clamp(0,1)*255).round()/255)
        else:y=predict(net,x).clamp(0,1)
        torch.cuda.synchronize()
        ms=(time.perf_counter()-start)*1000
        out=rgb(y)
        resp=dict(before=encode(raw),after=encode(out),ms=round(ms,1),fps=round(1000/ms,2),maps=[],boxes=[],quality=[])
        if model!="Official":
            m=b if model=="Blend" else net
            maps=list(m.exposure.maps)
            if model!="A":maps.extend(m.base.body[0].denoiser.bottleneck.maps)
            resp["maps"]=[scalar(v) for v in maps]
        if detect:
            for r in engine("detect")([raw[:,:,::-1].copy(),out[:,:,::-1].copy()],imgsz=480,conf=.25,verbose=False):
                resp["boxes"].append(encode(r.plot()[:,:,::-1]))
        if iq and min(raw.shape[:2])>=192:
            resp["quality"]=[round(engine(k)((y*255).round()/255).item(),3) for k in ("niqe","brisque")]
        resp["hist"]=[[[int(z) for z in np.histogram(v[:,:,c],64,(0,256))[0]] for c in range(3)] for v in (raw,out)]
        return resp
