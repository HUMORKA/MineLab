import time,statistics,json
from benchmark import *
@torch.inference_mode()
def speed():
    report=[]
    for key in ["Official","Full"]:
        m=technique(key)
        for h,w in [(720,1280),(1080,1920)]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x=torch.rand(1,3,h,w,device="cuda")
            result={"model":key,"height":h,"width":w,"params":sum(p.numel() for p in m.parameters())}
            try:
                for _ in range(3):predict(m,x)
                torch.cuda.synchronize()
                times=[]
                for _ in range(10):
                    start=time.perf_counter()
                    predict(m,x)
                    torch.cuda.synchronize()
                    times.append(1000*(time.perf_counter()-start))
                result.update(median_ms=statistics.median(times),fps=1000/statistics.mean(times),peak_gb=torch.cuda.max_memory_allocated()/1e9)
            except torch.cuda.OutOfMemoryError:
                result["error"]="OOM"
            print(result)
            report.append(result)
            Path("results/speed.json").write_text(json.dumps(report,indent=2))
        del m
if __name__=="__main__":speed()
