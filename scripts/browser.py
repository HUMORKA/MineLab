import subprocess,os,requests,lzma,hashlib
os.chdir("sources/ui-deps")
url="https://archive.ubuntu.com/ubuntu/"
needed={"libgbm1","libnss3","libpango-1.0-0"}
d=requests.get(url+"dists/jammy/main/binary-amd64/Packages.xz",timeout=90)
d.raise_for_status()
for para in lzma.decompress(d.content).decode().split("\n\n"):
    pkg=para.split("\n")[0].removeprefix("Package: ")
    if pkg not in needed:continue
    info=dict(l.split(": ",1) for l in para.splitlines() if ": " in l and not l.startswith(" "))
    data=requests.get(url+info["Filename"],timeout=70).content
    assert hashlib.sha256(data).hexdigest()==info["SHA256"]
    open(pkg+".deb","wb").write(data)
    print(pkg)
