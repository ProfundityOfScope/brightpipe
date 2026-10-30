"""
Does a bit of planning and setup for the rest of the pipeline.

Stages the idifits files, checks they all belong to one session, and writes
a read-only report of the calibration tables each one carries (GAIN_CURVE,
SYSTEM_TEMPERATURE) so hand-applied ANTAB fixes can be eyeballed before
import. Nothing here touches the contents of the files.
"""

import os
import json
import shutil
from glob import glob

from .. import idi

IDI_DIR = 'work/idifiles'
IDI_REPORT = 'work/support/idi_tables.json'   # workdir-relative
DIRS = [
    IDI_DIR,
    'work/support',
    'work/calibration'
]


def run(ctx):
    ctx.session_id = os.path.basename(os.path.normpath(ctx.workdir))

    # Set up directories
    for d in DIRS:
        os.makedirs(ctx.path(d), exist_ok=True)

    idi_dir = ctx.path(IDI_DIR)

    # Stage any idifits still loose in the workdir
    for src in glob(ctx.path('*.idifits')):
        shutil.move(src, os.path.join(idi_dir, os.path.basename(src)))

    # Validate we actually have data to work with
    staged = sorted(glob(os.path.join(idi_dir, '*.idifits')))
    if not staged:
        raise FileNotFoundError(
            f'no .idifits files found in {ctx.workdir} or {idi_dir}'
        )
    print(f'[prepwork] {len(staged)} idifits file(s) staged in {IDI_DIR}/')

    # One session per workdir: a stray file copied from another session is
    # the mistake this guards against.
    parsed = [p for p in (idi.parse_filename(f) for f in staged) if p]
    codes = sorted({p['session'] for p in parsed})
    if len(codes) > 1:
        raise RuntimeError(
            f'idifits files in {idi_dir} come from more than one session: '
            f'{codes}')
    if codes:
        ctx.session_code = codes[0]
        ctx.phase_centers = sorted({p['src'] for p in parsed})
        if codes[0].lower() not in ctx.session_id.lower():
            print(f'[prepwork] warning: session code {codes[0]} from the '
                  f'file names does not appear in the directory name '
                  f'{ctx.session_id!r}')
        print(f'[prepwork] session {codes[0]}, '
              f'{len(ctx.phase_centers)} phase center(s): '
              f'SRC{", SRC".join(map(str, ctx.phase_centers))}')
    else:
        print('[prepwork] file names do not follow the VLBA_<session>_..._'
              'SRC<n>_ pattern; skipping session/phase-center checks')

    # Read-only report of what calibration tables each file carries
    reports = [idi.inspect(f) for f in staged]
    report_path = ctx.path(IDI_REPORT)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(reports, f, indent=2)
    print('\n'.join(idi.summary(r) for r in reports))
    print(f'[prepwork] table report -> {IDI_REPORT}')

    ctx.save()
