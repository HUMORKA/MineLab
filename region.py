"""Display two explicitly fixed crops of the first CMUID image, no brightness edits."""
from PIL import Image,ImageDraw
from pathlib import Path
base=Path("results/cmuid")
canvas=Image.new("RGB",(4*306,466),"white")
for i,k in enumerate(["Raw","Official","Full","Blend"]):
    orig=Image.open(base/(k+".png")).convert('RGB')
    im=orig.resize((300,200))
    draw=ImageDraw.Draw(im)
    for j,area in enumerate([(69,16,229,84),(174,123,334,191)]):
        crop=orig.crop(area).resize((300,127))
        canvas.paste(crop,(306*i,206+j*132))
        draw.rectangle(tuple(int(v*.625) for v in area),outline="#ed3637",width=2)
    canvas.paste(im,(306*i,0))
canvas.save("docs/cmuid_roi.png")
