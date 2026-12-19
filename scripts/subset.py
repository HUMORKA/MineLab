"""CRC-checked prefix sample from one solid stream, never run code in the archive."""
from pathlib import Path
import io, zlib, py7zr, requests, time, concurrent.futures as cf, csv
from PIL import Image, ImageStat
from index7 import size,item
root=Path("data/DsLMF")
root.mkdir(exist_ok=True)
chunk=8*1024**2
def part(i):
    p=Path("sources")/f"prefix-{i:03}.part"
    start=i*chunk
    stop=start+chunk-1
    if not p.exists() or p.stat().st_size!=chunk:
        for trial in range(5):
            try:
                with requests.get("https://api.figshare.com/v2/file/download/40215118",headers={"Range":f"bytes={start}-{stop}"},stream=True,timeout=(15,90)) as r:
                    assert r.status_code==206 and r.headers["Content-Range"]==f"bytes {start}-{stop}/{size}"
                    buf=r.content
                    assert len(buf)==chunk
                    p.write_bytes(buf)
                    break
            except Exception as e:
                print(i,type(e).__name__)
                time.sleep(2**trial)
        else: raise RuntimeError(i)
    return p
with cf.ThreadPoolExecutor(5) as pool,open("sources/prefix.bin","wb") as out:
    for i,p in enumerate(pool.map(part,range(56))):
        out.write(p.read_bytes())
        if i%8==0: print("part",i)
with py7zr.SevenZipFile("sources/index.7z") as ar,open("sources/prefix.bin","rb") as raw,open(root/"manifest.csv","w") as csvout:
    writer=csv.writer(csvout)
    writer.writerow(["file","source","mean","crc32"])
    raw.seek(32+ar.header.main_streams.packinfo.packpos)
    folder=ar.header.main_streams.unpackinfo.folders[0]
    dec=folder.get_decompressor(ar.header.main_streams.packinfo.packsizes[0])
    n=0
    for f in ar.files:
        if f.is_directory or f.folder is not folder: continue
        buf=bytearray()
        while len(buf)<f.uncompressed:
            x=dec.decompress(raw,f.uncompressed-len(buf))
            if not x and raw.tell()>=56*chunk: break
            buf.extend(x)
        if len(buf)!=f.uncompressed: break
        assert zlib.crc32(buf)==f.crc32
        if not f.filename.endswith(".jpg"): continue
        img=Image.open(io.BytesIO(buf)).convert("L")
        b=ImageStat.Stat(img).mean[0]
        dest=root/f"{n:06}.jpg"
        dest.write_bytes(buf)
        writer.writerow([dest.name,f.filename,round(b,3),f.crc32])
        n+=1
        if n%250==0: print(n,f.filename)
        if n>=4800: break
    print("extracted",n)
