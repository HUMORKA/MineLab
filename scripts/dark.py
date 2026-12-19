"""Uniform reservoir from a documented prefix ending on a category boundary.
Thresholds fixed before extraction. Only retain CRC-verified nonduplicate frames.
"""
from index7 import size
import csv, io, hashlib, time, random, concurrent.futures as cf, collections, zlib, py7zr,requests
from pathlib import Path
from PIL import Image,ImageStat
path=Path("data/DsLMF_dark")
path.mkdir(exist_ok=True)
chunk=8*1024**2
K=1500
def part(i):
    old=Path("sources",f"prefix-{i:03}.part")
    if old.exists() and old.stat().st_size==chunk:return old.read_bytes()
    cache=Path("sources/dark-cache")
    cache.mkdir(exist_ok=True)
    dest=cache/f"block{i}.bin"
    if dest.exists() and dest.stat().st_size==chunk:return dest.read_bytes()
    session=requests.Session()
    session.trust_env=False
    start=i*chunk
    stop=start+chunk-1
    for j in range(7):
        try:
            with session.get('https://ndownloader.figshare.com/files/40215118',headers={"Range":f"bytes={start}-{stop}"},timeout=(12,85),stream=True) as r:
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{stop}/{size}':raise ValueError((r.status_code,r.headers.get("Content-Range")))
                a=r.content
                if len(a)!=chunk:raise ValueError(len(a))
                dest.write_bytes(a)
                return a
        except Exception as ex:
            print("retry",i,j,type(ex).__name__,str(ex)[:65])
            time.sleep(min(2**j,10))
    raise IOError(i)
class Stream:
    def __init__(self,pool):
        self.pool=pool
        self.pos=0
        self.waiting={}
    def tell(self):return self.pos
    def read(self,n):
        buf=bytearray()
        while n>0:
            i,k=divmod(self.pos,chunk)
            for a in range(i,i+4):
                if a not in self.waiting:self.waiting[a]=self.pool.submit(part,a)
            m=min(n,chunk-k)
            buf.extend(self.waiting[i].result()[k:k+m])
            n-=m
            self.pos+=m
            if k+m==chunk:del self.waiting[i]
        return bytes(buf)
def run():
    rng=random.Random(42)
    reserve=[]
    seen=set()
    excluded={hashlib.sha256(f.read_bytes()).digest() for f in Path("data/DsLMF").glob("*.jpg")}
    groups=collections.Counter()
    total=eligible=0
    previous=None
    with cf.ThreadPoolExecutor(4) as pool,py7zr.SevenZipFile("sources/index.7z") as z:
        fd=z.header.main_streams.unpackinfo.folders[0]
        dec=fd.get_decompressor(z.header.main_streams.packinfo.packsizes[0])
        raw=Stream(pool)
        raw.pos=32+z.header.main_streams.packinfo.packpos
        for f in z.files:
            if f.is_directory or f.folder is not fd:continue
            group=f.filename.split('/')[2]
            if previous and group!=previous and eligible>=K:break
            previous=group
            b=bytearray()
            while len(b)<f.uncompressed:
                s=dec.decompress(raw,f.uncompressed-len(b))
                if not s and dec.consumed>=dec.input_size:raise IOError(f.filename)
                b.extend(s)
            assert zlib.crc32(b)==f.crc32
            if not f.filename.endswith('.jpg'):continue
            total+=1
            groups[group]+=1
            if total%1000==0:print("scanned",total,"eligible",eligible,"MB",raw.pos//1000000,group)
            key=hashlib.sha256(b).digest()
            if key in seen or key in excluded:continue
            seen.add(key)
            im=Image.open(io.BytesIO(b)).convert('L')
            grey=ImageStat.Stat(im).mean[0]
            if not 5<=grey<=85:continue
            eligible+=1
            idx=eligible-1 if eligible<=K else rng.randrange(eligible)
            if idx>=K:continue
            name=f'{idx:05}.jpg'
            value=[name,f.filename,grey,key.hex()]
            if len(reserve)<=idx:reserve.append(value)
            else:reserve[idx]=value
            (path/name).write_bytes(b)
    print("FINAL",total,eligible,len(reserve),dict(groups))
    with open(path/'manifest.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['file','source','mean','sha256'])
        w.writerows(reserve)
    assert len(reserve)==K
if __name__=='__main__':run()
