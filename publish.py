"""Produce parallel LaTeX and PDF manuscripts from the same audited tables."""
import os,csv,typst,pymupdf as fitz
from pathlib import Path
os.chdir("docs")
def esc(s):
    return s.replace("#","\\#").replace("_","\\_").replace("%","\\%").replace("&","\\&")
def safe(s):
    for c in "_$@#*<>":
        s=s.replace(c,"\\"+c)
    return s
def table(stem):
    a=list(csv.reader(open(stem+".csv")))
    m=len(a[0])
    cells=[]
    tex=[]
    for i,row in enumerate(a):
        u=[]
        for j,s in enumerate(row):
            typ=safe(s)
            latex=esc(s)
            if i==0:
                typ="*"+typ+"*"
                latex=r"\textbf{"+latex+"}"
            elif j and a[0][j] in ["psnr","ssim","lpips","niqe","brisque","loe","Haze NIQE","CMUID NIQE","AP50","AP50-95","Recall","No helmet","Helmet"]:
                desc=a[0][j] not in ["lpips","niqe","brisque","loe","Haze NIQE","CMUID NIQE"]
                v=sorted(set(float(x[j]) for x in a[1:]),reverse=desc)
                if float(s)==v[0]:
                    typ="#text(fill: sea, weight: 700)["+typ+"]"
                    latex=r"\textbf{"+latex+"}"
                elif len(v)>1 and float(s)==v[1]:
                    typ="#underline["+typ+"]"
                    latex=r"\underline{"+latex+"}"
            cells.append("["+typ+"]")
            u.append(latex)
        tex.append(" & ".join(u)+r" \\"+("\n\\midrule" if not i else ""))
    text='#block(width:100%)[#set align(center)\n#set text(size:8.7pt)\n#table(columns: '+str(m)+',align: center,inset: (x:7pt,y:4pt),stroke:none,fill: (_,y)=>if y==0 {rgb("#d9eceb")} else if calc.odd(y){rgb("#f2f6f8")},'+",".join(cells)+')]\n'
    latex="\\begin{center}\\small\\begin{tabular}{l"+"r"*(m-1)+"}\\toprule\n"+"\n".join(tex)+"\n\\bottomrule\\end{tabular}\\end{center}"
    return text,latex
def render(id):
    label="RESEARCH PAPER" if id=="paper" else "DESIGN REPORT"
    t=['''#let sea=rgb("#00756e")
#set page(paper:"a4", margin:(x:20mm,top:22mm,bottom:20mm),
header: [#text(size:8pt,fill:sea)[MINE LAB  /  '''+label+'''] #h(1fr) #text(size:8pt)[RETINEXMAMBA   +   GPU 3090] #line(length:100%,stroke:0.55pt+sea)],
footer: [#text(fill:rgb("#587384"),size:8pt)[UNDERGROUND IMAGING     /     2026] #h(1fr) #context counter(page).display("01")])
#set text(font:("Noto Sans CJK SC","Libertinus Serif"),size:10.2pt,lang:"zh",fill:rgb("#193349"))
#set par(leading:0.63em,justify:true,spacing:0.82em)
#show heading.where(level:1): it=>block(below:13pt)[#text(size:19pt,weight:700)[#it.body]]
#show heading.where(level:2): it=>block(above:10pt,below:5pt)[#text(size:12pt,weight:700,fill:sea)[#it.body]]
''']
    l=[r"""\documentclass[a4paper,11pt]{article}
\usepackage{xeCJK}
\IfFileExists{../sources/CJK.otf}{
  \setCJKmainfont[Path=../sources/,AutoFakeBold=1.5]{CJK.otf}
  \setCJKsansfont[Path=../sources/,AutoFakeBold=1.5]{CJK.otf}
}{
  \setCJKmainfont[AutoFakeBold=1.5]{FandolSong-Regular.otf}
  \setCJKsansfont[AutoFakeBold=1.5]{FandolHei-Regular.otf}
}
\linespread{1.18}
\setlength{\emergencystretch}{3em}
\raggedbottom
\usepackage[margin=22mm]{geometry}
\usepackage{graphicx,booktabs,amsmath,xcolor}
\setlength{\parskip}{0.52em}
\begin{document}"""]
    n=0
    for s in Path(id+".txt").read_text().splitlines():
        if not s.strip():continue
        tag=s[0]
        v=s[1:].strip()
        if tag=="=":
            if n:t.append("#pagebreak()");l.append(r"\clearpage")
            n+=1
            t.append("= "+safe(v))
            l.append(r"\section*{"+esc(v)+"}")
        elif tag=="+":
            t.append("== "+safe(v))
            l.append(r"\subsection*{"+esc(v)+"}")
        elif tag=="@":
            x,y=table(v)
            t.append(x)
            l.append(y)
        elif tag=="!":
            f,width=v.split()
            t.append('#align(center)[#image("'+f+'",width:'+width+'%)]')
            l.append(r"\begin{center}\includegraphics[width="+str(float(width)/100)+r"\linewidth]{"+f.replace(".svg",".pdf")+r"}\end{center}")
        elif tag=="$":
            a,b=v.split("|")
            t.append("$ "+a+" $")
            l.append(r"\["+b+r"\]")
        elif tag=="~":
            t.append('#block(width:100%,inset:9pt,fill:rgb("#ebf5f3"),radius:3pt)[#text(size:9pt)['+safe(v)+']]')
            l.append(r"\begin{quote}\small "+esc(v)+r"\end{quote}")
        else:
            t.append(safe(s))
            l.append(esc(s).replace("×10⁻⁷",r"\(\times 10^{-7}\)").replace("×",r"\(\times\)").replace("±",r"\(\pm\)").replace("–","--"))
    if id=="paper":
        l[0]=l[0].replace("a4paper,11pt","a4paper,10pt").replace("1.18","1.05").replace("0.52em","0.30em").replace("margin=22mm","margin=20mm")
    if id=="design":
        t[0]=t[0].replace("size:10.2pt","size:11.0pt").replace("leading:0.63em","leading:0.69em")
    Path(id+".tex").write_text("\n\n".join(l+[r"\end{document}"]))
    Path(id+".typ").write_text("\n\n".join(t))
    typst.compile(id+".typ",output=id+".pdf",font_paths=["../sources"])
    doc=fitz.open(id+".pdf")
    print(id,len(doc),"planned",n,[(len(p.get_text()),round(max((b[3] for b in p.get_text("blocks") if 52<b[1]<780),default=0))) for p in doc])
    for j,p in enumerate(doc):
        assert len(p.get_text())>80
        p.get_pixmap(matrix=fitz.Matrix(1.15,1.15)).save(id+str(j+1)+".png")
for key in ("paper","design"):
    if Path(key+".txt").exists():render(key)
