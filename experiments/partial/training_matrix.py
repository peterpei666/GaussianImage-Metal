import json,subprocess,sys,random
from pathlib import Path
from statistics import median
repo=Path.cwd();out=repo/'runs/performance/relaxed-math-20261126'
src=Path('/private/tmp/gi-metal-relaxed')
worker=repo/'runs/performance/raster-detail-20261125/paired.py'
rng=random.Random(34); results=[]
for scene in ('kodim01','0828x2'):
 for kind in ('cholesky','rs'):
  procs={}
  try:
   for name in ('base','compact','lane8','lane32','backward-fma'):
    procs[name]=subprocess.Popen([sys.executable,str(worker),'--worker','--source',str(src/name),'--scene',scene,'--kind',kind,'--phase','train','--batch','8'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
   checks={n:json.loads(p.stdout.readline()) for n,p in procs.items()}
   raw=[]
   for i in range(8):
    row={}
    for n in rng.sample(list(procs),len(procs)):
     p=procs[n]; p.stdin.write('1\n');p.stdin.flush()
     row[n]=json.loads(p.stdout.readline())
    raw.append(row)
   summary={n:dict(us=median(r[n]['wall'] for r in raw),delta=median(r[n]['wall']-r['base']['wall'] for r in raw)) for n in procs}
   results.append(dict(scene=scene,model=kind,summary=summary,checks=checks,pairs=raw))
   (out/'training-matrix.json').write_text(json.dumps(results,indent=2)+'\n')
   print(scene,kind,summary,flush=True)
  finally:
   for p in procs.values(): p.stdin.close()
   for p in procs.values(): p.wait()
