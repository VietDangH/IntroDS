"""Build a portable, self-contained code and results archive from the prior release."""
import hashlib
from pathlib import Path
import zipfile
import json
import sys

PRIOR='cf41fa2395521ebe11a513410dc71f5e733aee35ac8f280c10c74db8cbc6cc6c'


def package(source,dest):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==PRIOR
    files={}
    with zipfile.ZipFile(source) as old:
        for name in old.namelist():
            assert not name.startswith('refine/')
            files[name]=old.read(name)
    for pattern in ['*.py','*.md','*.json','*.ipynb','reports/*.md','results/*.csv','results/*.json']:
        for p in Path('refine').glob(pattern):
            files[p.as_posix()]=p.read_bytes()
    assert len([p for p in files if p.startswith('refine/reports/')])==6
    assert 'refine/results/timing.json' in files
    files['refine/SHA256SUMS.txt']=''.join(hashlib.sha256(files[k]).hexdigest()+'  '+k+'\n'
                                          for k in sorted(files)).encode()
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name,blob in sorted(files.items()):
            z.writestr(zipfile.ZipInfo(name,date_time=(2026,12,13,0,0,0)),blob,compress_type=8,compresslevel=9)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None and len(files)==len(z.namelist())
        assert all(z.read(name)==data for name,data in files.items())
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix('.sha256').write_bytes((digest+'  '+dest.name+'\n').encode())
    print(len(files),dest.stat().st_size,digest)


if __name__=='__main__':
    package(*map(Path,sys.argv[1:]))
