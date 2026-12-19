"""One-image command line inference, with benchmark quantization and no web resizing."""
import argparse
from pathlib import Path
from PIL import Image
import torch
from extra import technique,load,predict,rgb,load_mixer

@torch.inference_mode()
def enhance(path,model):
    x=load(path)
    if min(x.shape[-2:])<8:raise ValueError("Both dimensions must be at least 8 pixels")
    if model=='Blend':
        def q(m):return (predict(technique(m),x).clamp(0,1)*255).round()/255
        z=load_mixer()(x,q('Official'),q('Full'))
    elif model.startswith('expanded') or model=='scratch':
        from expanded import saved
        z=predict(saved(model),x)
    else:z=predict(technique(model),x)
    return rgb(z)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--model',choices=['Raw','Gamma','Official','Control','A','B','Full','Blend','expanded42','expanded43','expanded44','scratch'],default='Official')
    opt=cli.parse_args()
    if opt.output.suffix.lower()!='.png' or opt.output.exists():
        cli.error('Choose a new PNG output path')
    raw=enhance(opt.input,opt.model)
    opt.output.parent.mkdir(parents=True,exist_ok=True)
    with opt.output.open('xb') as f:Image.fromarray(raw).save(f,format='PNG')
    print(opt.model,raw.shape,opt.output)
