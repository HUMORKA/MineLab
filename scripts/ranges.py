"""Bounded and resumable range download. Verify publisher hash before use."""
from pathlib import Path
import requests, hashlib, json, time, concurrent.futures as cf, sys
def fetch(url,size,path,digest,threads=4,chunk=8*1024**2):
    dst=Path(path)
    parts=dst.parent/(dst.name+".parts")
    parts.mkdir(exist_ok=True)
    def get(i):
        p=parts/str(i)
        hi=min(i+chunk,size)-1
        if p.exists() and p.stat().st_size==hi-i+1:
            return p
        for attempt in range(6):
            try:
                r=requests.get(url,headers={"Range":f"bytes={i}-{hi}"},timeout=(18,90),stream=True)
                with r:
                    assert r.status_code==206 and r.headers["Content-Range"]==f"bytes {i}-{hi}/{size}",r.status_code
                    b=r.content
                    assert len(b)==hi-i+1
                    p.write_bytes(b)
                return p
            except Exception as e:
                print(i,attempt,type(e).__name__)
                time.sleep(2**attempt)
        raise ValueError(i)
    with cf.ThreadPoolExecutor(threads) as pool:
        for n,p in enumerate(pool.map(get,range(0,size,chunk))):
            if n%8==0: print("received",p.name,"of",size)
    h=hashlib.new("sha256" if len(digest)==64 else "md5")
    with dst.with_suffix(".partial").open("wb") as out:
        for i in range(0,size,chunk):
            b=(parts/str(i)).read_bytes()
            h.update(b)
            out.write(b)
    assert h.hexdigest()==digest
    dst.with_suffix(".partial").rename(dst)
    print("VERIFIED",dst,digest)
if __name__=="__main__":
    repo="CHXD-Liquidity/lol-v2"
    d=requests.get(f"https://huggingface.co/api/datasets/{repo}?blobs=true",timeout=45).json()
    for f in d["siblings"]:
        if f["rfilename"]=="LOL-"+sys.argv[1]+".zip":
            name=f["rfilename"]
            print(f)
            fetch("https://huggingface.co/datasets/"+repo+"/resolve/"+d["sha"]+"/"+name,f["size"],"sources/verified-"+name,f["lfs"]["sha256"])
