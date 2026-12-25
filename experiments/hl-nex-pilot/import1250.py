"""Create a separate, auditable recovery run with the original immutable model and AdamW files."""
import argparse
import copy
import json
import os
import shutil
from pathlib import Path
from laland.hl_config import digest,identity
from laland.hl_checkpoint import publish
from laland.data import checksum
from laland.hl_train import options,configuration

ROOT=Path(__file__).resolve().parent
OLD=ROOT/'a05'
PINS={954:"8cbea6b8a439a7a7c34392fecfb6e48221bffa09a5c9634a2dc35e4536ba8262",
      1250:"6060d48adee4323a3566be56d88e13ce7189e86825e3b11098d20cb329d7576b"}
KNOBS={"activation_gib","min_power","ce_live_gib"}

def read(p):
    return json.loads(p.read_text())

def require(test,msg):
    if not test: raise ValueError(msg)

def hardware(path):
    info,=[json.loads(line) for line in path.read_text().splitlines() if line.startswith('{"source"')]
    require(info['source']==identity(),'trainer version')
    return info['target']

def compatible(src,dst):
    for t in (src,dst):
        require(t['nodes']==1 and t['gpus_per_node']==8 and len(t['workers'])==8,'layout')
        require(len({w['gpu'] for w in t['workers']})==8,'GPU identity')
    for a,b in zip(src['workers'],dst['workers']):
        require('H100' in b['model'] and b['memory']>=78*2**30,'H100 80GB required')
        for key in set(a)|set(b):
            if key not in ('gpu','host','memory'):
                require(a.get(key)==b.get(key),'target mismatch: '+key)

def original(path,arm):
    m=read(path/'complete.json')
    expected=m.pop('digest')
    require(digest(m)==expected and m['version']=='hl_pair_v1','manifest integrity')
    require(m['source']==m['run']['source']==identity(),'source mismatch')
    require(m['run']==read(path.parent/'run.json'),'run mismatch')
    require(m['run']['phase']=='train' and m['run']['variant']==arm,'wrong arm')
    require(path.name==f"step-{m['step']:08d}",'step mismatch')
    if m['step'] in PINS and path.parent.parent==OLD:
        require(expected==PINS[m['step']],'changed input')
    require(set(m['files'])=={'L.pt','H.pt',*[f'rank-{i}.pt' for i in range(8)]},'missing files')
    for f in m['files']: require((path/f).is_file(),f)
    return m

def imported(src,out,m,run):
    # The trainer performs full payload hash verification during check and restore.
    require(not out.exists(),'output already exists')
    out.mkdir()
    dest=out/src.name
    dest.mkdir()
    for f in m['files']:
        try: os.link(src/f,dest/f)
        except OSError: shutil.copyfile(src/f,dest/f)
    lineage=dict(parent=str(src),parent_digest=digest(m),previous_run=m['run'],
                 new_run=run,step=m['step'],files=m['files'])
    publish(out/'resume-import.json',lineage)
    publish(out/'run.json',run)
    new=dict(m,run=run,imported_from=dict(checkpoint=str(src),digest=digest(m),
             previous_import=m.get('imported_from')))
    publish(dest/'complete.json',dict(new,digest=digest(new)))
    publish(out/'checkpoints.json',dict(latest=[src.name],milestones=[src.name],
        best=[m['validation'],src.name] if m['validation'] is not None else None))

def plan(target,candidate,prior):
    low_path=OLD/'low/step-00000954'
    low=original(low_path,'low')
    saved=original(prior,'iterative')
    require(1250<=saved['step']<3815 and saved['run']['branch']==954,'wrong training position')
    require(saved['run']['foundation']==low['files']['L.pt'],'wrong foundation')
    require(saved['run']['data']==low['run']['data']==checksum(ROOT/'store/manifest.json'),'bad corpus')
    for prev in [low['run'],saved['run']]:
        compatible(prev['target'],target)
    ref=read(OLD/f'sweep-iterative/{candidate}-screen/run.json')
    require(ref['phase']=='screen' and ref['variant']=='iterative','candidate invalid')
    run=dict(saved['run'],target=target,config=ref['config'])
    require(run==dict(ref,phase='train',target=target),'continuation metadata mismatch')
    a,b=saved['run']['config'],run['config']
    changes={k:[a.get(k),b.get(k)] for k in set(a)|set(b) if a.get(k)!=b.get(k)}
    require(set(changes)<=KNOBS,'model or schedule changed')
    require(run['horizon']==3815 and run['seed']==42 and run['world']==8,'wrong schedule')
    require(run['layout']==dict(world=8,local=8,sharded=False,micro=16,accumulation=1),'DDP layout')
    print('Restore',prior,'as',candidate,'from step',saved['step'],'changes',changes,flush=True)
    return low_path,low,saved,run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('candidate',choices=['I','H'])
    p.add_argument('prior',type=Path)
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    a=p.parse_args()
    target=hardware(a.root/'hardware.log')
    lp,low,m,run=plan(target,a.candidate,a.prior)
    cli=options(argparse.ArgumentParser()).parse_args(a.arguments)
    c=configuration(cli)
    c['text_vocab']=run['config']['text_vocab']
    require(c==run['config'] and cli.steps==cli.horizon==3815 and cli.history
            and cli.variant=='iterative' and cli.seed==42 and cli.save_every==250
            and cli.micro==16,'launch arguments')
    if not (a.root/'foundation').exists():
        imported(lp,a.root/'foundation',low,dict(low['run'],target=target))
    imported(a.prior,a.root/a.candidate/'iterative',m,run)
