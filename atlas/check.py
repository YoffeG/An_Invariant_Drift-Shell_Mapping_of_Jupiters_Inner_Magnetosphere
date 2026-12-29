"""Cross-check the root tables against atlas.csv (standard library only)."""
import csv
import lzma
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def records(path):
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def check():
    master = {p['row_id']: p for p in records(ROOT/'atlas.csv')}
    counts = {k: Counter() for k in master}
    for partition in sorted((ROOT/'branch').glob('*.csv.xz')):
        matched = set()
        for p in records(ROOT/'candidates'/partition.name):
            k = p['row_id']
            counts[k]['candidates'] += 1
            if p['accepted'] == '1':
                counts[k]['accepted_records'] += 1
                if p['matched_point_id']:
                    matched.add((k, p['matched_point_id'], p['west_deg'], p['r0_RJ'], p['alpha_deg']))
        for p in records(partition):
            k = p['row_id']
            c = counts[k]
            c['n_phi'] += 1
            if p['state'] != 'accepted':
                c['no_selection'] += 1
                continue
            matched.remove((k, p['point_id'], p['west_deg'], p['r0_RJ'], p['alpha_deg']))
            c['accepted_selected'] += 1
            c['loss_selected'] += int(p['sample_loss'])
            if not p['eq_west_deg'] or not p['r_eq_RJ'] or p['sample_match'] != '1':
                raise ValueError(f"Missing equator: {k} at {p['west_deg']}")
        if matched:
            raise ValueError(f"Unmatched point IDs in {partition.name}")
        for p in records(ROOT/'table'/partition.name):
            c = counts[p['row_id']]
            if p['root_id']:
                c['table_roots'] += 1
            if p['root_id'] in ('', '1'):
                c['table_saved_sets'] += 1
        stages = ROOT/'staged'/partition.name
        if stages.exists():
            for p in records(stages):
                if p['candidate_id']:
                    counts[p['row_id']]['staged_roots'] += 1
        print(partition.name, 'checked', flush=True)
    total = Counter()
    for k, c in counts.items():
        for key in ('n_phi', 'candidates', 'accepted_records', 'accepted_selected',
                    'loss_selected', 'no_selection', 'table_roots', 'table_saved_sets',
                    'staged_roots'):
            if c[key] != int(master[k][key]):
                raise ValueError((k, key, c[key], master[k][key]))
        total.update(c)
    print(len(master), 'conditions')
    for name, count in total.items():
        print(name, count)


if __name__ == '__main__':
    check()
