from pathlib import Path
import json,subprocess,sys
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
import numpy as np
from PIL import Image
import torch
from gaussianimage import _read_checkpoint,_model
from gsplat import backend
out=Path(__file__).resolve().parent
images=out/'images'
images.mkdir(exist_ok=True)
rng=np.random.default_rng(712)
Image.fromarray(rng.integers(0,256,(1,1,3),dtype=np.uint8)).save(images/'pixel.png')
Image.fromarray(rng.integers(0,256,(37,35),dtype=np.uint8)).save(images/'gray.png')
Image.fromarray(rng.integers(0,256,(9,17,4),dtype=np.uint8)).save(images/'alpha.png')
Image.fromarray(rng.integers(0,256,(33,257,3),dtype=np.uint8)).save(images/'wide.jpg')
Image.fromarray(rng.integers(0,65536,(7,23),dtype=np.uint16)).save(images/'gray16.png')
Image.fromarray(rng.random((19,29),dtype=np.float32)).save(images/'float.tiff')
for kind in ('cholesky','rs'):
 fit=out/f'cli-fit-{kind}'
 quant=out/f'cli-quant-{kind}'
 evaluate=out/f'cli-evaluate-{kind}'
 commands=[
 [sys.executable,'-m','gaussianimage','train',str(images),'--backend','metal','--model',kind,
  '--points','7','--iterations','2','--lr','.003','-o',str(fit)],
 [sys.executable,'-m','gaussianimage','quantize',str(images),'--backend','metal','--checkpoint',str(fit),
  '--iterations','2','-o',str(quant)],
 [sys.executable,'-m','gaussianimage','evaluate',str(images),'--backend','metal','--checkpoint',str(quant),
  '--checkpoint-name','gaussian_model.best.pth.tar','-o',str(evaluate)],
 [sys.executable,'-m','gaussianimage','render','--backend','metal',
  '--checkpoint',str(quant/'pixel/gaussian_model.best.pth.tar'),'-o',str(out/f'pixel-{kind}.png')]]
 for command in commands:
  subprocess.run(command,cwd=root,check=True)
 assert len(json.loads((evaluate/'summary.json').read_text()))==6
 assert Image.open(out/f'pixel-{kind}.png').size==(1,1)
print('CLI train / quantize / evaluate / render passed on 6 synthetic formats for both models')
