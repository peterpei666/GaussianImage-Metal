import subprocess,sys,json
from pathlib import Path
repo=Path.cwd()
worker=repo/'runs/performance/raster-detail-20261125/paired.py'
checks=[]
for source in (Path('/private/tmp/gi-metal-relaxed/compact'),repo):
 p=subprocess.run([sys.executable,str(worker),'--worker','--source',str(source),'--scene','kodim01','--kind','rs','--phase','train'],input='',text=True,capture_output=True,check=True)
 checks.append(json.loads(p.stdout.splitlines()[0]))
assert checks[0]==checks[1],checks
print('Production training parameters, gradients, optimizer state and loss match isolated compact-reduction candidate')
