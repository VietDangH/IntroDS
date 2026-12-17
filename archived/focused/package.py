"""Bundle the frozen release and the focused study with deterministic ZIP metadata."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import sys


def package(previous, dest):
    assert sha256(previous.read_bytes()).hexdigest()=='5617b1f2fab0eb2f323b3e3abe5607c4eaabf69a3ec9dfaf36c6f456473413c4'
    with ZipFile(previous) as z:
        files = {n:z.read(n) for n in z.namelist()}
    for pattern in ('*.py','*.md','*.ipynb','results/*.json','results/*.csv'):
        for p in Path('focused').glob(pattern):
            files[p.as_posix()] = p.read_bytes()
    assert 'focused/results/paired.csv' in files
    with ZipFile(dest,'w') as z:
        for name,blob in sorted(files.items()):
            info = ZipInfo(name,(2026,12,13,0,0,0))
            info.create_system = 3
            z.writestr(info,blob,compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(dest) as z:
        assert z.testzip() is None and all(z.read(n)==v for n,v in files.items())
    digest = sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix('.sha256').write_bytes((digest+'  '+dest.name+'\n').encode())
    print(len(files),dest.stat().st_size,digest)


if __name__=='__main__':
    package(*map(Path,sys.argv[1:]))
