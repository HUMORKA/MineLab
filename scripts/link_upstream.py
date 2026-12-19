"""Restore relative links after checking out the matching upstream commit."""
from pathlib import Path
from subprocess import check_output
import os
root=Path.cwd()
upstream=root/'RetinexMamba'
expected='2ba2ba54214f0762db091601c06a1de74eae98ff'
assert check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()==expected
for source,link in [(root/'app',upstream/'app'),(root/'MineRetinexMamba_arch.py',upstream/'basicsr/models/archs/MineRetinexMamba_arch.py')]:
    assert source.exists()
    if link.is_symlink() or link.exists():assert source.resolve()==link.resolve()
    else:link.symlink_to(os.path.relpath(source,link.parent),target_is_directory=source.is_dir())
    print(link,'OK')
