"""
Does a bit of planning and setup for the rest of the pipeline.

Stages the idifits files and the sched ``<exp>_mpc.key``, checks they all
belong to one session, derives the role of every field from the key
(``ctx.fields``, see ``brightpipe/schedule.py``), and writes a read-only
report of the calibration tables each file carries (GAIN_CURVE,
SYSTEM_TEMPERATURE) so hand-applied ANTAB fixes can be eyeballed before
import. Nothing here touches the contents of the files.
"""

import os
import json
import shutil
from glob import glob

from .. import idi
from .. import schedule

IDI_DIR = 'work/idifiles'
KEY_DIR = 'work/schedule'
IDI_REPORT = 'work/support/idi_tables.json'       # workdir-relative
SCHEDULE_REPORT = 'work/support/schedule.json'    # workdir-relative
DIRS = [
    IDI_DIR,
    KEY_DIR,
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

    # The schedule: exactly one <exp>_mpc.key, staged like the idifits. It
    # is where field roles come from; without it nothing downstream can tell
    # a target from a calibrator.
    key_dir = ctx.path(KEY_DIR)
    for src in glob(ctx.path('*.key')):
        shutil.move(src, os.path.join(key_dir, os.path.basename(src)))
    key_path = schedule.find_key(key_dir)
    fields = schedule.fields_from_key(key_path)
    parsed_key = schedule.parse_key(key_path)
    code = getattr(ctx, 'session_code', None)
    if code and parsed_key['experiment'] and parsed_key['experiment'].upper() != code.upper():
        print(f'[prepwork] warning: key file is for {parsed_key["experiment"]}, '
              f'the idifits files are {code}')
    ctx.schedule_key = os.path.relpath(key_path, ctx.workdir)
    ctx.fields = fields
    with open(ctx.path(SCHEDULE_REPORT), 'w', encoding='utf-8') as f:
        json.dump({'key_file': os.path.basename(key_path),
                   'experiment': parsed_key['experiment'],
                   'fields': fields}, f, indent=2)
    print(f'[prepwork] schedule {os.path.basename(key_path)}:')
    print(schedule.summary(fields))
    print(f'[prepwork] field table -> {SCHEDULE_REPORT}')

    # Read-only report of what calibration tables each file carries
    reports = [idi.inspect(f) for f in staged]
    report_path = ctx.path(IDI_REPORT)
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(reports, f, indent=2)
    print('\n'.join(idi.summary(r) for r in reports))
    print(f'[prepwork] table report -> {IDI_REPORT}')

    ctx.save()
