from server import app,FileResponse

@app.get("/ui.css")
def style():return FileResponse("app/ui.css")
@app.get("/ui.js")
def script():return FileResponse("app/ui.js")

@app.get("/font.otf")
def font():return FileResponse("sources/CJK.otf")

from pathlib import Path
from fastapi import HTTPException, Response
import os,threading
REPORTS = {
    "compare.html": "实验对照",
    "paper-v2.pdf": "论文增补版",
    "design-v2.pdf": "设计报告增补版",
    "supplement.pdf": "追加实验",
    "experiments.zip": "实验代码与统计",
    "paper.pdf": "研究论文",
    "design.pdf": "设计报告",
    "source.zip": "文稿与源码",
}
def available():
    return {k:v for k,v in REPORTS.items() if Path("docs",k).is_file()}
@app.get("/capabilities")
def capabilities():
    return {"stream":camera().startswith(("rtsp://","rtsps://")),"reports":available()}
@app.get("/reports/{filename}")
def report(filename:str):
    if filename not in available():raise HTTPException(404,"Unknown report")
    return FileResponse(Path("docs",filename))
def camera():
    return os.environ.get("MINELAB_RTSP","")
camera_lock=threading.Lock()
@app.get("/stream.jpg")
def snapshot():
    if not capabilities()["stream"]:raise HTTPException(404,"Stream not configured")
    if not camera_lock.acquire(blocking=False):raise HTTPException(429,"Camera busy")
    try:
        import cv2
        cap=cv2.VideoCapture()
        try:
            if not cap.open(camera(),cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,4000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,4000]):
                raise HTTPException(503,"Stream unavailable")
            good,frame=cap.read()
            if not good:raise HTTPException(503,"Frame unavailable")
            good,data=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,95])
            if not good:raise HTTPException(503,"Encoding failed")
            return Response(data.tobytes(),media_type="image/jpeg",headers={"Cache-Control":"no-store"})
        finally:cap.release()
    finally:camera_lock.release()
