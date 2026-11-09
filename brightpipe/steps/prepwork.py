"""
Check the inputs, then stage them.

Order: which idifits files are there; is there a ``<exp>_mpc.key`` (stop if
not); are the idifits files whole, one session with Tsys and gain-curve
entries for every antenna (stop if not); only then move everything into the
working directories, parse the key into ``ctx.fields`` and write the reports.
Nothing here touches the contents of any file.
"""

REQUIRES = ()   # steps that must be complete before this one runs

import os
import json
import shutil
from glob import glob

from .. import idi
from .. import schedule

IDI_DIR = 'work/idifiles'
KEY_DIR = 'work/support'                          # the <exp>_mpc.key lives with the reports
IDI_REPORT = 'work/support/idi_tables.json'       # workdir-relative
SCHEDULE_REPORT = 'work/support/schedule.json'    # workdir-relative
DIRS = [IDI_DIR, 'work/support', 'work/calibration']


def run(ctx):
    ctx.session_id = os.path.basename(os.path.normpath(ctx.workdir))

    # 1. What idifits files do we have (loose in the workdir or already staged)?
    idifits = sorted(glob(ctx.path('*.idifits')) + glob(ctx.path(IDI_DIR, '*.idifits')))
    if not idifits:
        raise FileNotFoundError(f'no .idifits files in {ctx.workdir} or {IDI_DIR}/')
    print(f'[prepwork] {len(idifits)} idifits file(s)')

    # 2. Is there a schedule? Field roles come from it; nothing works without it.
    key_path = schedule.find_key(ctx.workdir, ctx.path(KEY_DIR))

    # 3. Are the files whole: one session, and Tsys plus a gain-curve row for
    #    every antenna? Tsys cannot be invented later (the hand edit, as for
    #    BB435C); fixgains rewrites gain rows but cannot create them.
    reports = [idi.inspect(f) for f in idifits]
    parsed = [p for p in (idi.parse_filename(f) for f in idifits) if p]
    codes = sorted({p['session'] for p in parsed})
    if len(codes) > 1:
        raise RuntimeError(f'idifits files come from more than one session: {codes}')
    problems = [f'{r["file"]}: {p}' for r in reports
                for p in idi.check_tables(r, ctx.config.tsys_missing_ok)]
    if problems:
        raise RuntimeError(
            '[prepwork] idifits files are not ready for import:\n  ' + '\n  '.join(problems)
            + '\nFix the files by hand (casavlbitools.fitsidi.append_tsys / append_gc) or '
              'list antennas that were never observed in config.tsys_missing_ok, then rerun.')
    print('\n'.join(idi.summary(r) for r in reports))
    print('[prepwork] calibration tables complete in every file')

    # 4. Stage everything and record what we learned.
    for d in DIRS:
        os.makedirs(ctx.path(d), exist_ok=True)
    for src in idifits:
        if os.path.dirname(src) != ctx.path(IDI_DIR):
            shutil.move(src, ctx.path(IDI_DIR, os.path.basename(src)))
    if os.path.dirname(key_path) != ctx.path(KEY_DIR):
        dst = ctx.path(KEY_DIR, os.path.basename(key_path))
        shutil.move(key_path, dst)
        key_path = dst

    if codes:
        ctx.session_code = codes[0]
        ctx.phase_centers = sorted({p['src'] for p in parsed})
        if codes[0].lower() not in ctx.session_id.lower():
            print(f'[prepwork] warning: session code {codes[0]} does not appear in the '
                  f'directory name {ctx.session_id!r}')
        print(f'[prepwork] session {codes[0]}, phase centers SRC{", SRC".join(map(str, ctx.phase_centers))}')
    else:
        print('[prepwork] file names do not follow the VLBA_<session>_..._SRC<n>_ pattern')

    fields = schedule.fields_from_key(key_path)
    key = schedule.parse_key(key_path)
    code = getattr(ctx, 'session_code', None)
    if code and key['experiment'] and key['experiment'].upper() != code.upper():
        print(f'[prepwork] warning: key file is for {key["experiment"]}, the idifits files are {code}')
    ctx.schedule_key = os.path.relpath(key_path, ctx.workdir)
    ctx.schedule_file = SCHEDULE_REPORT
    ctx.fields = fields            # in-memory cache; state.json keeps the path
    print(f'[prepwork] schedule {os.path.basename(key_path)}:')
    print(schedule.summary(fields))

    with open(ctx.path(IDI_REPORT), 'w', encoding='utf-8') as f:
        json.dump(reports, f, indent=2)
    with open(ctx.path(SCHEDULE_REPORT), 'w', encoding='utf-8') as f:
        json.dump({'key_file': os.path.basename(key_path), 'experiment': key['experiment'],
                   'fields': fields}, f, indent=2)
    print(f'[prepwork] reports -> {IDI_REPORT}, {SCHEDULE_REPORT}')
    ctx.save()
