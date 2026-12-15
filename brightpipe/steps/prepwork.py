"""
Check the inputs, then stage them.

Order: which idifits files are there; is there a ``<exp>_mpc.key`` (stop if
not); are the idifits files whole, one session with Tsys and gain-curve
entries for every antenna, and does the key explain every source they carry
(stop if not); only then move the files into input/, keep the parsed key as
``ctx.fields`` and write the reports. Nothing here touches the contents of
any file.
"""

REQUIRES = ()   # steps that must be complete before this one runs

import os
import json
import shutil
from glob import glob

from .. import idi
from .. import layout
from .. import schedule

IDI_REPORT = layout.report('idi_tables.json')


def run(ctx):
    ctx.session_id = os.path.basename(os.path.normpath(ctx.workdir))

    # 1. What idifits files do we have (loose in the workdir or already staged)?
    idifits = sorted(glob(ctx.path('*.idifits')) + glob(ctx.path(layout.INPUT, '*.idifits')))
    if not idifits:
        raise FileNotFoundError(f'no .idifits files in {ctx.workdir} or {layout.INPUT}/')
    print(f'[prepwork] {len(idifits)} idifits file(s)')

    # 2. Is there a schedule? Field roles come from it; nothing works without it.
    key_path = schedule.find_key(ctx.workdir, ctx.path(layout.INPUT))

    # 3. Are the files whole: one session, and Tsys plus a gain-curve row for
    #    every antenna? Tsys cannot be invented later (the hand edit, as for
    #    BB435C); fixgains rewrites gain rows but cannot create them.
    #    Each file is printed with its verdict as it is read, so a stop
    #    further down comes after the state of every file is on the page.
    reports = []
    for f in idifits:
        report = idi.inspect(f)
        reports.append(report)
        print(idi.summary(report, ctx.config.tsys_missing_ok), flush=True)
    parsed = [p for p in (idi.parse_filename(f) for f in idifits) if p]
    codes = sorted({p['session'] for p in parsed})
    if len(codes) > 1:
        raise RuntimeError(f'idifits files come from more than one session: {codes}')
    problems = []
    ready = 0
    for r in reports:
        found = idi.check_tables(r, ctx.config.tsys_missing_ok)
        if not found:
            ready += 1
        for p in found:
            problems.append(f'{r["file"]}: {p}')
    print(f'[prepwork] {ready} of {len(reports)} files pass the table check')
    if problems:
        raise RuntimeError(
            '[prepwork] idifits files are not ready for import:\n  ' + '\n  '.join(problems)
            + '\nFix the files by hand (casavlbitools.fitsidi.append_tsys / append_gc) or '
              'list antennas that were never observed in config.tsys_missing_ok, then rerun.')
    print('[prepwork] calibration tables complete in every file')

    # 3b. Does the schedule explain every source in the files? Cheaper to
    #     learn here than after the import.
    fields = schedule.fields_from_key(key_path)
    key = schedule.parse_key(key_path)
    sources = set()
    for r in reports:
        sources.update(r.get('sources', []))
    bad = schedule.unexplained_sources(fields, sorted(sources), ctx.config.field_roles)
    if bad:
        raise RuntimeError(
            f'[prepwork] sources in the idifits files that the schedule does not explain: '
            f'{bad}. Add them to config.field_roles (science/amp_cal/phase_cal) or fix the '
            f'key file, then rerun.')
    print(f'[prepwork] schedule explains all {len(sources)} sources in the files')

    # 4. Stage everything and record what we learned.
    for d in (layout.INPUT, layout.MS, layout.CAL, layout.REPORTS, layout.PLOTS, layout.LOGS):
        os.makedirs(ctx.path(d), exist_ok=True)
    for src in idifits:
        if os.path.dirname(src) != ctx.path(layout.INPUT):
            shutil.move(src, ctx.path(layout.INPUT, os.path.basename(src)))
    if os.path.dirname(key_path) != ctx.path(layout.INPUT):
        dst = ctx.path(layout.INPUT, os.path.basename(key_path))
        shutil.move(key_path, dst)
        key_path = dst

    if codes:
        ctx.session_code = codes[0]
        phase_centers = sorted({p['src'] for p in parsed})
        if codes[0].lower() not in ctx.session_id.lower():
            print(f'[prepwork] warning: session code {codes[0]} does not appear in the '
                  f'directory name {ctx.session_id!r}')
        print(f'[prepwork] session {codes[0]}, phase centers SRC{", SRC".join(map(str, phase_centers))}')
    else:
        print('[prepwork] file names do not follow the VLBA_<session>_..._SRC<n>_ pattern')

    code = ctx.session_code
    if code and key['experiment'] and key['experiment'].upper() != code.upper():
        print(f'[prepwork] warning: key file is for {key["experiment"]}, the idifits files are {code}')
    ctx.fields = fields            # in-memory cache; the file below is the record
    print(f'[prepwork] schedule {os.path.basename(key_path)}:')
    print(schedule.summary(fields))

    with open(ctx.path(IDI_REPORT), 'w', encoding='utf-8') as f:
        json.dump(reports, f, indent=2)
    with open(ctx.path(layout.SCHEDULE), 'w', encoding='utf-8') as f:
        json.dump({'key_file': os.path.basename(key_path), 'experiment': key['experiment'],
                   'fields': fields}, f, indent=2)
    print(f'[prepwork] reports -> {IDI_REPORT}, {layout.SCHEDULE}')
    ctx.save()
