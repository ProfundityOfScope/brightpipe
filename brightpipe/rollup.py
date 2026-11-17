"""
Concatenate several sessions' tables into one directory:

    python -m brightpipe.rollup <out_dir> <session_dir> [<session_dir> ...]

fields.csv, components.csv and calibrators.csv are the catalog tables with
their session column; flags.csv has the flagged fraction per stage and
runs.csv the step durations. Nothing in CASA is needed.
"""

import os
import csv
import json
import argparse

from . import layout


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('out_dir')
    parser.add_argument('sessions', nargs='+')
    args = parser.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    tables = {'fields': [], 'components': [], 'calibrators': [], 'flags': [], 'runs': []}
    for session_dir in args.sessions:
        state = json.load(open(os.path.join(session_dir, 'state.json'), encoding='utf-8'))['state']
        session = state.get('session_code') or state.get('session_id') or os.path.basename(session_dir)
        tables['fields'] += read_csv(os.path.join(session_dir, layout.CATALOG, 'catalog_fields.csv'))
        tables['components'] += read_csv(os.path.join(session_dir, layout.CATALOG, 'catalog.csv'))
        tables['calibrators'] += read_csv(os.path.join(session_dir, layout.CATALOG, 'calibrators.csv'))
        report_path = os.path.join(session_dir, layout.FLAG_REPORT)
        if os.path.exists(report_path):
            for entry in json.load(open(report_path, encoding='utf-8')):
                tables['flags'].append({'session': session, 'stage': entry['stage'],
                                        'total': entry.get('total')})
        for step, seconds in (state.get('durations') or {}).items():
            tables['runs'].append({'session': session, 'step': step, 'seconds': seconds})
    for name, rows in tables.items():
        write_csv(os.path.join(args.out_dir, f'{name}.csv'), rows)
        print(f'{name}.csv: {len(rows)} rows')


if __name__ == '__main__':
    main()
