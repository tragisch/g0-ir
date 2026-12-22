import json, tempfile, struct, os, sys
import hashlib
from itertools import permutations
from pathlib import Path
root = Path(sys.argv[1]).resolve()
baseline, candidate, output = (Path(s).resolve() for s in sys.argv[2:5])
previous = Path(sys.argv[5]).resolve() if len(sys.argv) > 5 else None
selected = set(sys.argv[6:])
source_only = "--source-only" in selected
selected.discard("--source-only")
os.chdir(root)
sys.path.insert(0, str(root))
import benchmarks.run as run
from plugins.pytorch.torch_to_g0_ir import export_model
run.count = 1 if source_only else 500
warmup = 1 if source_only else 50
cases = {}
def measure(name, inputs, expected, model=None, graph=None):
    batch = 64 if name.startswith('delay_three') else {'mv_63_17': 64, 'conv_relu_pool_dense': 16, 'tinymodel': 16}.get(name, 1)
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp)
        if model is not None:
            export_model(model, inputs, graph_name=name, output_path=d/'model.json', weights_path=d/'model.girw')
        elif graph is not None:
            (d/'model.json').write_text(json.dumps(graph, separators=(',', ':')))
        else:
            (d/'model.json').write_bytes((run.CORPUS/f'{name}.g0-ir.json').read_bytes())
        for i, x in enumerate(inputs):
            (d/f'{i}.bin').write_bytes(x.numpy().tobytes() if model is not None else struct.pack(f'<{len(x)}f', *x))
        engines = {'baseline': baseline, 'candidate': candidate}
        if previous is not None:
            engines['previous'] = previous
        runs = []
        orders = list(permutations(engines)) if previous is not None else [list(engines)[::(-1 if i % 2 else 1)] for i in range(5)]
        if source_only:
            orders = [list(engines)]
        for order in orders:
            record = {}
            for label in order:
                phases = {}
                stats, _ = run.rust_run([engines[label], d, str(warmup), str(run.count), str(batch)], expected, batch, phases)
                record[label] = {'phases_ns': phases, **stats,
                                 'source_sha256': hashlib.sha256((d/'model.rs').read_bytes()).hexdigest()}
            runs.append(record)
        cases[name] = runs
        print(name, flush=True)
for fixture in run.fixtures():
    if not selected or fixture[0] in selected:
        measure(*fixture)
for name, inputs, model in run.torch_models():
    if selected and name not in selected:
        continue
    with run.torch.no_grad():
        expected = model(*inputs).detach().flatten().tolist()
    measure(name, inputs, expected, model)
output.write_text(json.dumps({'repeats': 1 if source_only else 6 if previous is not None else 5,
                              'warmup': warmup, 'samples': run.count,
                              'source_only': source_only, 'cases': cases}, indent=2)+'\n')
