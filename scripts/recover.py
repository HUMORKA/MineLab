"""Read intact members of interrupted ZIP. Accept only files matching Git object IDs."""
import json,hashlib,struct,zlib,collections
from pathlib import Path
from xml.etree import ElementTree as ET
tree=json.load(open("sources/helmet-tree.json"))["tree"]
objects={a["path"]:a for a in tree if a["type"]=="blob"}
root=Path("data/Helmet")
root.mkdir(exist_ok=True)
stats=collections.Counter()
labels=collections.Counter()
with open("sources/helmet.zip","rb") as fp:
    while True:
        head=fp.read(30)
        if len(head)<30 or head[:4]!=b"PK\x03\x04": break
        _,_,flags,codec,_,_,crc,length,orig,n,m=struct.unpack("<4s5H3I2H",head)
        name=fp.read(n).decode().partition("/")[2]
        fp.read(m)
        if name.endswith("/") and not length: continue
        if codec==8 and flags&8:
            obj=zlib.decompressobj(-15)
            data=bytearray()
            while not obj.eof:
                chunk=fp.read(65536)
                if not chunk: break
                data.extend(obj.decompress(chunk))
            if not obj.eof: break
            fp.seek(-len(obj.unused_data),1)
            assert fp.read(4)==b"PK\x07\x08"
            fp.read(12)
        else:
            content=fp.read(length)
            if len(content)!=length: break
            data=zlib.decompress(content,-15) if codec==8 else content
        if name not in objects: continue
        meta=objects[name]
        assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==meta["sha"]
        p=Path(name)
        if p.suffix.lower() not in (".xml",".jpg",".png",".txt",".jpeg"):continue
        if p.suffix.lower()==".xml":
            labels.update(o.text for o in ET.fromstring(data).findall("object/name"))
        (root/p.name).write_bytes(data)
        stats[p.suffix]+=1
        if sum(stats.values())%2000==0: print(stats)
print("verified",stats,labels.most_common(18))
