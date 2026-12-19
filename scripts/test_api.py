import requests,concurrent.futures as cf,time,json
from pathlib import Path
base="http://127.0.0.1:7868"
def test(k):
    data=Path("data/real/Test/Input/00690.png").read_bytes()
    start=time.monotonic()
    resp=requests.post(base+"/enhance",params={"model":k,"detect":k=="Blend","iq":k=="Blend"},files={"file":("x.png",data)},timeout=120)
    print(k,resp.status_code,flush=True)
    if k=="Invalid":
        assert resp.status_code==422
        return
    resp.raise_for_status()
    r=resp.json()
    assert r["after"].startswith("data:image/png") and len(r["hist"])==2
    if k=="Blend":assert len(r["boxes"])==len(r["quality"])==2
    if k=="Expanded42":assert len(r["maps"])==4
    return dict(model=k,maps=len(r["maps"]),boxes=len(r["boxes"]),quality=r["quality"],ms=r["ms"],elapsed=round(time.monotonic()-start,3))
for path in ("/","/sample","/ui.js","/ui.css","/vue.js"):
    assert requests.get(base+path).status_code==200
test("Invalid")
print(test("Blend"))
with cf.ThreadPoolExecutor(4) as pool:
    results=list(pool.map(test,["Official","A","B","Full","Blend","Expanded42"]))
print(results)
Path("results/api.json").write_text(json.dumps(results,indent=2))
