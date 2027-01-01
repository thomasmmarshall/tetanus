"""Validate released llama-bench samples and regenerate the throughput figure."""
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'm2'
rows = []
for line in (ROOT.parent / 'baseline-models.lock').read_text().splitlines():
    name, _, _, _, size, _ = line.split()
    samples = json.loads((DATA / f'{name}.json').read_text())
    if any(item['model_filename'] != f'models/{name}.gguf' or
           item['build_commit'] != '7b923e60a' for item in samples):
        raise ValueError(f'unexpected artifact or build for {name}')
    if name == 'muse-glimmer-30b':
        # The separate four-token CPU probe is never a warm Metal data point.
        item, = samples
        duration, = item['samples_ns']
        if (item['n_prompt'], item['n_gen'], item['n_gpu_layers'], item['devices']) != (0, 4, 0, 'none') or duration <= 0 or not math.isclose(4e9 / duration, item['avg_ts'], abs_tol=1e-6):
            raise ValueError('invalid Muse capacity probe')
        continue
    if len(samples) != 2:
        raise ValueError(f'{name} requires prompt and generation runs')
    means = []
    for item, workload in zip(samples, [(512, 0), (0, 128)]):
        if (item['n_gpu_layers'] != -1 or 'MTL' not in item['backends'].split(',')
                or item['gpu_info'] != 'Apple M2' or item['devices'] != 'auto'):
            raise ValueError(f'expected full Metal offload settings for {name}')
        if (item['n_prompt'], item['n_gen']) != workload:
            raise ValueError(f'wrong workload for {name}')
        times = item['samples_ns']
        if len(times) != 5 or min(times) <= 0:
            raise ValueError(f'incomplete samples for {name}')
        rates = [sum(workload) * 1e9 / t for t in times]
        mean = statistics.mean(rates)
        for actual, field in [(mean, 'avg_ts'), (statistics.stdev(rates), 'stddev_ts')]:
            if not math.isclose(actual, item[field], rel_tol=1e-5, abs_tol=0.0001):
                raise ValueError(f'{name} mismatched {field}')
        means.append(mean)
    rows.append((int(size), name, *means))

rows.sort()
height = 112 + len(rows) * 54
print(f'<svg xmlns="http://www.w3.org/2000/svg" width="780" height="{height}" viewBox="0 0 780 {height}">')
print('<rect width="100%" height="100%" fill="#101c2b" rx="12"/>')
print('<g font-family="system-ui,sans-serif" fill="#f4f6fa" font-size="15">')
print('<text x="22" y="30" font-size="19" font-weight="bold">Apple M2 · 8 GB · Q4_K_M · tokens per second</text>')
for col, title, color in [(2, 'Prompt · 512 tokens', '#72d9c1'), (3, 'Decode · 128 tokens', '#95baff')]:
    x = 188 + 298 * (col - 2)
    print(f'<text x="{x}" y="63" fill="{color}">{title}</text>')
    scale = 205 / max(row[col] for row in rows)
    for i, row in enumerate(rows):
        y = 84 + i * 54
        if col == 2:
            print(f'<text x="22" y="{y+17}">{row[1]}</text>')
        width = row[col] * scale
        print(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="22" fill="{color}" rx="3"/>')
        print(f'<text x="{x+width+7:.2f}" y="{y+17}">{row[col]:.1f}</text>')
print(f'<text x="22" y="{height-15}" fill="#becada" font-size="13">Mean of five warm samples per workload · independent scales · llama.cpp 7b923e60a</text></g></svg>')
