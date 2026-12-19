"""Research prototype. No optimizer, no state writes, no integration into the application."""
from pathlib import Path
import csv, sys
import torch
from torch import nn
from torch.nn import functional as F

class ExposureResidual(nn.Module):
    """Bounded, achromatic gain and offset with an optional spatial predictor."""
    def __init__(self, local=False, gain_limit=.20, offset_limit=.04):
        super().__init__()
        self.local=local
        self.gain_limit,self.offset_limit=gain_limit,offset_limit
        self.head=nn.Sequential(nn.Conv2d(10,16,1),nn.SiLU(),
                                nn.Conv2d(16,16,3,padding=1,padding_mode='replicate'),
                                nn.SiLU(),nn.Conv2d(16,2,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,y0):
        y=y0.clamp(0,1)
        h,w=x.shape[-2:]
        def pool(z):
            return F.avg_pool2d(z,16,16,ceil_mode=True,count_include_pad=False)
        u=x.mean(1,True)
        v=y.mean(1,True)
        peak=torch.maximum(x.amax(1,True),y.amax(1,True))
        texture=(u-F.avg_pool2d(u,3,1,1,count_include_pad=False)).abs()
        tiles=pool(torch.cat([u,v,(peak>.95).to(u.dtype),texture],dim=1))
        q=torch.tensor([.1,.5,.9],device=u.device,dtype=torch.float32)
        stats=torch.quantile(tiles[:,:2].flatten(2).float(),q,dim=2)
        stats=stats.permute(1,2,0).reshape(x.size(0),6,1,1).to(u.dtype)
        if not self.local:
            tiles=tiles.mean((2,3),keepdim=True)
        z=torch.cat([tiles,stats.expand(-1,-1,*tiles.shape[-2:])],dim=1)
        raw=self.head(z).tanh()
        if self.local:
            raw=F.interpolate(raw,(h,w),mode='bilinear',align_corners=False)
        a,b=raw.chunk(2,dim=1)
        gate=1.-.95*torch.sigmoid(20*(peak-.85))
        return (y+gate*(self.gain_limit*a*y+self.offset_limit*b)).clamp(0,1)

