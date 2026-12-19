"""Read 7z index from Figshare without extracting the 24 GB archive."""
import json, struct, zlib, subprocess
from pathlib import Path
item=json.load(open("sources/dsfiles.json"))["files"][0]
size=item["size"]
header=Path("sources/ds.head").read_bytes()
assert header.startswith(b"7z")
off,n,crc=struct.unpack("<QQI",header[12:])
start=32+off
print("index",start,n,size)
assert start+n==size
def fetch(start,end,out):
    subprocess.run(["curl","--range",f"{start}-{end}","--retry","3","-fsSL","--max-filesize",str(end-start+1),"https://api.figshare.com/v2/file/download/40215118","-o",out],check=True)
    assert Path(out).stat().st_size==end-start+1
if __name__=="__main__":
    tail=Path("sources/ds.tail")
    fetch(size-max(n,4194304),size-1,str(tail))
    last=tail.read_bytes()
    assert zlib.crc32(last[-n:])==crc
    with open("sources/index.7z","wb") as f:
        f.write(header)
        f.seek(size-len(last))
        f.write(last)
    print("7z metadata OK")
