"""Load only the upstream architecture modules, independent of BasicSR's CLI."""
from pathlib import Path
import sys, types
import torch
ROOT=Path(__file__).resolve().parent
ARCH=ROOT/"RetinexMamba/basicsr/models/archs"
pkg=types.ModuleType("rm_arch")
pkg.__path__=[str(ARCH)]
sys.modules["rm_arch"]=pkg
from rm_arch.RetinexMamba_arch import RetinexMamba
def baseline(dataset="LOL_v2_real"):
    net=RetinexMamba(n_feat=40,stage=1,num_blocks=[1,2,2])
    ckpt=ROOT/"RetinexMamba/pretrained_weights"/(dataset+".pth")
    params=torch.load(ckpt,map_location="cpu",weights_only=True)["params"]
    net.load_state_dict(params,strict=True)
    return net
if __name__=="__main__":
    from mamba_ssm import Mamba
    torch.manual_seed(42)
    x=torch.randn(2,64,16,device="cuda",requires_grad=True)
    y=Mamba(d_model=16,d_state=16,d_conv=4,expand=2).cuda()(x)
    y.mean().backward()
    assert torch.isfinite(x.grad).all()
    print("MAMBA FORWARD BACKWARD OK",y.shape)
    for name in ("LOL_v2_real","LOL_v1","LOL_v2_synthetic"):
        model=baseline(name).cuda().eval()
        with torch.no_grad():
            out=model(torch.rand(1,3,64,64,device="cuda"))
        assert out.shape==(1,3,64,64) and torch.isfinite(out).all()
        print("OK",name,out.shape,sum(p.numel() for p in model.parameters()))
