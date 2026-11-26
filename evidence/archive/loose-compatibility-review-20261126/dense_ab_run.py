import os,subprocess
from pathlib import Path
out=Path('runs/performance/compatibility-review-20261126')
checkpoint='runs/paper-products-final-20261126/big-images/IMG_0960/100000/step_20000/gaussian_model.pth.tar'
for phase,index in [('before',1),('after',1),('after',2),('before',2)]:
 args=['.venv/bin/python',str(Path(__file__).with_name('dense_ab_worker.py')),'--checkpoint',checkpoint,'--output',str(out/f'dense-{phase}-{index}.json')]
 if phase=='before':args+=['--library','.gsplat-build/metal-2f434a109bfd5b42.dylib']
 if phase=='before' and index==1:args+=['--save-image','/tmp/gi-review-dense-reference.pt']
 else:args+=['--reference-image','/tmp/gi-review-dense-reference.pt']
 subprocess.run(args,env={**os.environ,'PYTHONPATH':'.'},check=True)
