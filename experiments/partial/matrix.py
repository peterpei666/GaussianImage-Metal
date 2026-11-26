import json,shutil,subprocess,sys,random
from pathlib import Path
from statistics import median
repo=Path.cwd(); out=repo/'runs/performance/near-exact-20261125'
src=Path('/private/tmp/gi-metal-near-exact')
for name,bits in [('precise',0),('exp',0),('raster-fast',2),('fast',4),('unordered',1),('fast-unordered',5)]:
 p=src/name
 shutil.copytree(repo/'gsplat',p/'gsplat',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.so'))
 for f in repo.glob('*.py'): shutil.copy2(f,p/f.name)
 b=p/'gsplat/backend.py'; t=b.read_text().replace('ContextVar("gsplat_metal_options", default=0)',f'ContextVar("gsplat_metal_options", default={bits})')
 if name=='precise': t=t.replace('ContextVar("gsplat_fast_inference_exp", default=True)','ContextVar("gsplat_fast_inference_exp", default=False)')
 b.write_text(t)
worker=repo/'runs/performance/raster-detail-20261125/paired.py'
rng=random.Random(34); results=[]
for scene in ('kodim01','0828x2'):
 for kind in ('cholesky','rs'):
  procs={}
  try:
   for name in ('precise','exp','raster-fast','fast','unordered','fast-unordered'):
    procs[name]=subprocess.Popen([sys.executable,str(worker),'--worker','--source',str(src/name),'--scene',scene,'--kind',kind,'--phase','batch','--batch','16'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
   checks={n:json.loads(p.stdout.readline()) for n,p in procs.items()}
   raw=[]
   for i in range(8):
    row={}
    for n in rng.sample(list(procs),len(procs)):
     p=procs[n]; p.stdin.write('1\n');p.stdin.flush()
     row[n]=json.loads(p.stdout.readline())
    raw.append(row)
   summary={n:dict(us=median(r[n]['wall'] for r in raw),delta=median(r[n]['wall']-r['precise']['wall'] for r in raw)) for n in procs}
   results.append(dict(scene=scene,model=kind,summary=summary,checks=checks,pairs=raw))
   (out/'mode-batch16.json').write_text(json.dumps(results,indent=2)+'\n')
   print(scene,kind,summary,flush=True)
  finally:
   for p in procs.values(): p.stdin.close()
   for p in procs.values(): p.wait()
