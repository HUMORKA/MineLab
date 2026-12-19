"""Fetch an explicitly listed subset, retaining the original partitions."""
import json, concurrent.futures as cf, subprocess
from pathlib import Path
from PIL import Image
info=json.loads(Path("sources/lolv2-real.meta").read_text())
root=Path("data/real")
def get(name):
    dst=root/name
    dst.parent.mkdir(exist_ok=True,parents=True)
    url="https://huggingface.co/datasets/"+info["id"]+"/resolve/"+info["sha"]+"/"+name
    if not dst.exists():
        tmp=dst.with_suffix(".tmp")
        subprocess.run(["curl","--retry","2","-fsSL","--max-time","75",url,"-o",str(tmp)],check=True)
        with Image.open(tmp) as im:
            im.verify()
        tmp.rename(dst)
    return name
files=[a["rfilename"] for a in info["siblings"]]
work=[]
for split,limit in [("Train",80),("Test",100)]:
    names=sorted(x.split("/")[-1] for x in files if x.startswith(split+"/GT/"))
    for name in names[:limit]:
        for d in ["Input","GT"]:
            x="/".join((split,d,name))
            assert x in files,x
            work.append(x)
with cf.ThreadPoolExecutor(8) as pool:
    tasks=[pool.submit(get,f) for f in work]
    for i,t in enumerate(cf.as_completed(tasks)):
        if t.exception():
            print("failed",str(t.exception())[:180])
        elif i%10==0:
            print(i,t.result())
