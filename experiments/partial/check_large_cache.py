from pathlib import Path
import subprocess,sys,json,statistics
from benchmarks.paper_full_suite import save
root=Path('runs/performance/portable-final-20261126')
previous=(root/'baseline-library.txt').read_text()
rows=[]
for index,mode in enumerate(('old','new','new','old')):
 output=root/f'large-cache-{index}.json'
 command=[sys.executable,'benchmarks/portability_audit.py','--cases','large-state','--rounds','5','--repeats','16','--output',str(output)]
 if mode=='old':command+=['--library',previous]
 subprocess.run(command,check=True)
 rows.append(dict(mode=mode,rows=json.loads(output.read_text())['rows']))
summary=[]
for kind in ('cholesky','rs'):
 item=dict(model=kind)
 for mode in ('old','new'):
  candidates=[x for row in rows if row['mode']==mode for x in row['rows'] if x['model']==kind]
  item[mode+'_seconds_per_frame']=statistics.median(x['seconds_per_frame'] for x in candidates)
  item[mode+'_allocated_bytes']=[x['profile']['allocated_bytes'] for x in candidates]
 summary.append(item)
save(root/'large-cache-ab.json',dict(records=rows,summary=summary))
