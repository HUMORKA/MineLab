"""Estimate conv/matmul FLOPs and add a direct selective-scan recurrence count."""
from benchmark import technique
from rm_arch.SS2D_arch import SS2D
from torch.utils.flop_counter import FlopCounterMode
import torch,csv
@torch.no_grad()
def measure(m,w,h):
    records=[]
    def record(module,inputs):
        b,y,x,c=inputs[0].shape
        d,n=module.A_logs.shape
        records.append(b*y*x*d*(7*n+1))
    hooks=[v.register_forward_pre_hook(record) for v in m.modules() if isinstance(v,SS2D)]
    try:
        with FlopCounterMode(display=False) as counter:
            z=m(torch.rand(1,3,h,w,device="cuda"))
        ops=counter.get_total_flops()
        print(w,h,counter.get_flop_counts()["Global"],len(records),sum(records))
    finally:
        for handler in hooks:handler.remove()
    assert ops>0 and records
    return ops,sum(records)
if __name__=='__main__':
    with open("docs/flops.csv","w") as f:
        wr=csv.writer(f)
        wr.writerow(["Model","Height","Conv+MM G","Scan G","Est. G"])
        for name in ("Official","Full"):
            m=technique(name)
            (a,b),(c,d),(e,f3)=[measure(m,128*i,72*i) for i in (1,2,3)]
            # Fixed per-image overhead plus terms linear in the number of pixels.
            assert d==4*b and f3==9*b and 3*(e-a)==8*(c-a)
            for i in (10,15):
                op=(a+(c-a)*(i*i-1)/3)*1e-9
                scan=b*i*i*1e-9
                wr.writerow([name,72*i,*[round(v,2) for v in [op,scan,op+scan]]])
