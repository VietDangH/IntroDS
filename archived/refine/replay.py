"""Recreate the controlled study in a fresh Colab workspace using read-only Drive inputs."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import requests
from refine.final import read
from refine.features import ZHANG
from literature_map.index import file_hash
from comparison.encode import save


def command(module,*args):
    subprocess.run([sys.executable,'-m',module,*map(str,args)],check=True)


def replay(home,root,rebuild=False):
    prev=home/'IntroDS_3_comparison_20261213'
    release=home/'IntroDS_3_E6_refinement'
    root=root.resolve()
    if root in (prev.resolve(),release.resolve()) or (root/'lock.json').exists():
        raise ValueError('Choose a fresh output folder outside the archived runs')
    root.mkdir(parents=True,exist_ok=True)
    for name in ['plan.md','protocol.json']:
        shutil.copyfile(Path('refine')/name,root/name)
    data=Path('data')
    data.mkdir(exist_ok=True)
    for name in ['papers_final.jsonl','references_final.jsonl']:
        shutil.copyfile(home/'s2_data'/name,data/name)
    source='https://raw.githubusercontent.com/KongLongGeFDU/TaxoBench/main/dataset/data.jsonl'
    response=requests.get(source,timeout=120)
    response.raise_for_status()
    (data/'zhang.jsonl').write_bytes(response.content)
    assert file_hash(data/'zhang.jsonl')==ZHANG
    # assemble writes its timing to the given directory. Only inputs are linked.
    with tempfile.TemporaryDirectory(dir='.') as folder:
        stage=Path(folder)
        for name in ['corpus.json','exclusions.json','lexical.sqlite','embeddings']:
            (stage/name).symlink_to((prev/name).resolve(),target_is_directory=name=='embeddings')
        command('comparison.prepare','assemble',stage)
        assert read(stage/'assembled.json')['manifest']==read(prev/'assembled.json')['manifest']
        shutil.copyfile(stage/'assembled.json',root/'assembled.json')
    if rebuild:
        command('literature_map','models')
        command('refine.features',prev,root)
    else:
        shutil.copytree(release/'mini',root/'mini',dirs_exist_ok=True)
        for name in ['mini_queries.npz','external_queries.npz']:
            shutil.copyfile(release/name,root/name)
    if not Path('mini').exists():
        shutil.copytree(release/'model','mini')
    command('refine.panels',prev,root)
    for stage in ['dev','external','test']:
        command('refine.study',prev,root,stage)
    command('refine.collect',root)
    target=Path('replay-service')
    command('refine.benchmark',prev,root,target)
    command('refine.diagnostics',prev,root,target)
    command('refine.sensitivity',prev,root,target)
    for name in ['sensitivity.csv','sensitivity_detail.csv','example.json','timing.json','exposure.json']:
        shutil.copyfile(root/name,root/'release'/name)
    from refine.analyze import summarize
    summarize(root/'release')
    command('refine.verify',root/'release')
    for task in ['test','external']:
        name=task+'_ids.json'
        expected=read(release/'release'/name)
        actual=read(root/'release'/name)
        print(task,'matching Final top 30',sum(actual[k]['Final']==r['Final'] for k,r in expected.items()),'/',len(expected))
    print('Results',root/'release')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--rebuild',action='store_true',help='Regenerate MiniLM blocks and external query vectors')
    a=p.parse_args()
    replay(a.home,a.output,a.rebuild)
