"""Summarize matched benchmarks per operator with native copy and dispatch counts."""
from pathlib import Path
from statistics import median
import json

root = Path(__file__).resolve().parent
stages = 'stages'
project_vjp = 'resident_stage.project_backward'
parameter_vjp = 'resident_stage.parameter_backward'
output = {}
for phase in ('training', 'render', 'batch16'):
    rows = json.loads((root/f'final-{phase}-paired.json').read_text())
    groups = []
    for result in rows:
        pairs = result['pairs']
        records = []
        for a,b in pairs:
            a,b = ({key: value for key, value in record[stages].items() if key.startswith('resident_stage.')}
                   for record in (a,b))
            if project_vjp in b and parameter_vjp not in b and parameter_vjp in a:
                a['projection_and_parameter_vjp'] = a.pop(project_vjp) + a.pop(parameter_vjp)
                b['projection_and_parameter_vjp'] = b.pop(project_vjp)
            records.append((a,b))
        keys = sorted({k for a,b in records for group in (a,b) for k in group})
        values = {}
        for key in keys:
            times = [(a.get(key,0.0),b.get(key,0.0)) for a,b in records if key in a or key in b]
            values[key.removeprefix('resident_stage.')] = dict(
                baseline_median_us=median(a for a,_ in times), optimized_median_us=median(b for _,b in times),
                paired_median_delta_us=median(b-a for a,b in times))
        native = 'training_batch' if phase=='training' else 'resident_forward'
        groups.append(dict(scene=result['scene'], model=result['model'], wall_change_pct=100*median(
            (b['wall']-a['wall'])/a['wall'] for a,b in pairs), stages=values,
            gpu_paired_delta_us=median(b['gpu'][native]-a['gpu'][native] for a,b in pairs),
            native={key:[median(p[i]['gpu'][key] for p in pairs) for i in (0,1)]
                    for key in ('dispatches','buffer_bytes','copy_in_bytes','copy_out_bytes','fixed_tile_id_bytes','backward_work_order_bytes')
                    if key in pairs[0][0]['gpu']}))
    output[phase] = groups
(root/'operator-comparison.json').write_text(json.dumps(output,indent=2))
