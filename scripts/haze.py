import zipfile,requests,hashlib,json,concurrent.futures,io
from pathlib import Path
from PIL import Image
def scene(meta):
    data=requests.get(meta["download_url"],timeout=130).content
    assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==meta["sha"]
    root=Path("data/MineHazeData")/meta["name"][:3]
    root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files=[name for name in z.namelist() if name.lower().endswith((".png",".jpg",".jpeg",".bmp")) and not name.startswith("__MACOSX")]
        print(meta["name"],len(files),files[:3])
        (root/"index.json").write_text(json.dumps(files))
        for i,f in enumerate(files):
            b=z.read(f)
            Image.open(io.BytesIO(b)).verify()
            (root/(str(i).zfill(5)+Path(f).suffix.lower())).write_bytes(b)
with concurrent.futures.ThreadPoolExecutor(3) as ex:
    list(ex.map(scene,json.load(open("sources/haze.json"))))
