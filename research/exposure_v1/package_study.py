"""Bundle reviewed numerical artifacts and code only. No input images or model weights."""
from pathlib import Path
import json,zipfile,hashlib
D=Path(__file__).resolve().parent
R=D/'release'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def make():
    bundle=R/'experiments.zip'
    files=set()
    for pattern in [
        '*.py','*.md','*.csv','*.yml','*.sha256','meta.json','s*/*.csv','s*/selection.json',
        'r?/*.csv','r?/*.md','r?/*.sha256','r?/s*/*.csv','r?/s*/selection.json',
        'detail/*.csv','detail/plan.md','frame/*.csv','frame/picks.json','frame/plan.md',
        'det/plan.md','det/results.csv','det/trained.sha256','det/thresholds.json',
        'det/scale/*.csv','det/scale/plan.md','det/fit_*/results.csv',
        'det/operating/*.json','det/operating/*_counts.csv','det/operating/*_frames.csv','det/operating/*_boxes.csv',
        'release/compare.html','release/*.csv','release/contrast.svg','release/supplement.typ','release/supplement.pdf'
    ]:
        files.update(p for p in D.glob(pattern) if p.is_file())
    files.update([D.parent/'lit_20261219'/p for p in ['references.bib','README.md','diagnose.py','check_stats.py','profile_split.py','strata.py','compare_mix.py','sanity.py','exposure_probe.py','decomposition.csv','decomposition_summary.csv','validation.csv','validation_summary.csv','split_means.csv','strata.csv','compare_mix.csv','stats.log','exposure_probe.log','profile.log']])
    members={}
    for p in sorted(files):
        assert p.is_file() and p.resolve().is_relative_to(D.parent) and not p.is_symlink()
        assert p.suffix.lower() in ['.py','.md','.csv','.pdf','.log','.yml','.bib','.json','.typ','.html','.svg','.sha256']
        name='research/'+p.relative_to(D.parent).as_posix()
        members[name]=sha(p)
    with zipfile.ZipFile(bundle.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,'research/'+p.relative_to(D.parent).as_posix())
        z.writestr('SHA256SUMS.txt',''.join(d+'  '+name+'\n' for name,d in members.items()))
    with zipfile.ZipFile(bundle.with_suffix('.tmp')) as z:
        assert z.testzip() is None and len(z.namelist())==len(members)+1
        assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in members.items())
    bundle.with_suffix('.tmp').replace(bundle)
    print(len(members),'verified archive members',bundle.stat().st_size)
    (R/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in sorted(R.iterdir()) if p.suffix in ['.html','.pdf','.zip','.csv','.typ','.svg'] and not p.name.startswith('check')))
if __name__=='__main__':make()
