from pathlib import Path
import subprocess,sys
from types import SimpleNamespace
import torch
import benchmarks.big_images as module
from gaussianimage import _read_checkpoint
root=Path('runs/performance/big-images-20261126')
if len(sys.argv)==1:
 for mode,expected in [('interrupt',77),('resume',0),('full',0)]:
  r=subprocess.run([sys.executable,__file__,mode])
  assert r.returncode==expected,(mode,r.returncode)
 first,_=_read_checkpoint(root/'resume-case/synthetic/33/step_00004/gaussian_model.pth.tar')
 second,_=_read_checkpoint(root/'full-case/synthetic/33/step_00004/gaussian_model.pth.tar')
 for name in first:torch.testing.assert_close(first[name],second[name],atol=2e-6,rtol=2e-5)
 (root/'resume-check-passed.txt').write_text('Interrupted after step 2, restored optimizer+scheduler, final step-4 weights agree within 2e-6 / 2e-5.\n')
 print('RESUME VERIFIED',flush=True)
else:
 mode=sys.argv[1]
 args=SimpleNamespace(image=root/'smoke-input/synthetic.png',points=33,model='rs',mode='current',iterations=4,every=2,render_repeats=2,render_batch=2,metric_threads=2,stripe_rows=37,output=root/('full-case' if mode=='full' else 'resume-case')/'synthetic'/'33')
 if mode=='interrupt':
  collect=module.collect
  def stop(*args):
   collect(*args)
   raise RuntimeError('Intentional checkpoint-boundary interruption')
  module.collect=stop
 try:
  module.worker(args)
 except RuntimeError as error:
  if str(error)=='Intentional checkpoint-boundary interruption':sys.exit(77)
  raise
