import json, os, sys, random, subprocess
from pathlib import Path
from statistics import median
out=Path(__file__).resolve().parent
src=Path('/private/tmp/gi-metal-mse-reduction')
rng=random.Random(77)
rows=[]
for scene in ('kodim01','0828x2'):
 for model in ('cholesky','rs'):
    procs={}
    try:
        for n in (256,1,128):
            procs[n]=subprocess.Popen([sys.executable,str(out/'worker.py'),'--worker','--source',str(src/str(n)),'--scene',scene,'--kind',model,'--phase','train'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        checks={n:json.loads(proc.stdout.readline()) for n,proc in procs.items()}
        raw=[]
        for _ in range(9):
            row={}
            for n in rng.sample(list(procs),len(procs)):
                proc=procs[n]
                proc.stdin.write('32\n')
                proc.stdin.flush()
                row[n]=json.loads(proc.stdout.readline())
            raw.append(row)
        s={}
        for n in (1,128,256):
            delta=[a-b for a,b in zip(checks[n]['losses'],checks[256]['losses'])]
            snap=checks[n]['snapshot']
            assert snap==checks[256]['snapshot'], [k for k in snap if snap[k]!=checks[256]['snapshot'][k]]
            stage='resident_stage.mse_reduce'
            s[n]=dict(snapshot_equal=True,changed_losses=sum(d!=0 for d in delta),max_loss_abs=max(map(abs,delta)),max_loss_rel=max(abs(d/b) for d,b in zip(delta,checks[256]['losses'])),stage_us=median(r[n]['stages'][stage] for r in raw),stage_delta_us=median(r[n]['stages'][stage]-r[256]['stages'][stage] for r in raw),wall_delta_us=median(r[n]['wall']-r[256]['wall'] for r in raw),gpu_delta_us=median(r[n]['gpu']['training_batch']-r[256]['gpu']['training_batch'] for r in raw))
        rows.append(dict(scene=scene,model=model,summary=s,checks=checks,pairs=raw))
        (out/'paired.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(scene,model,s,flush=True)
    finally:
        for proc in procs.values(): proc.stdin.close()
        for proc in procs.values(): proc.wait()
