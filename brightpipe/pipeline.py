"""
Run the steps that are not complete yet in a session directory, in the order
of config.ALL_STEPS.

    python -m brightpipe.pipeline [session_dir] [-f step] [-r] [--fields A,B]

-f reruns from a step (its products and those of later steps are dropped
first), -r ignores state.json, --fields restricts applysplit, imaging and
the catalog to a few fields for a quick experiment.
"""

import os
import time
import importlib
import argparse as ap
from datetime import datetime, timezone

from brightpipe import flags, layout, provenance, schedule, summary
from brightpipe.config import ALL_STEPS
from brightpipe.context import PipelineContext


def forget_products(ctx, names):
    """Drop the caltables and flag-report stages the steps ``names`` produce,
    so a rerun from the first of them starts without their old outputs"""
    tables = []
    stages = []
    for name in names:
        mod = importlib.import_module(f'brightpipe.steps.{name}')
        tables.extend(getattr(mod, 'CALTABLES', ()))
        stages.extend(getattr(mod, 'FLAG_STAGES', ()))
    ctx.drop_caltables(tables)
    flags.drop_flag_stages(ctx, stages)


# The steps that work field by field. A --fields run does them for its fields
# only and does not mark them complete, so the next plain run does every field.
SUBSET_STEPS = ('applysplit', 'imaging', 'catalog', 'association')


def start_log(ctx):
    """Send the CASA log of this run to logs/ instead of the current directory"""
    os.makedirs(ctx.path(layout.LOGS), exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    new = ctx.path(layout.LOGS, f'casa-{stamp}.log')
    if not layout.send_casa_log(new):
        return None
    print(f'[pipeline] CASA log: {os.path.relpath(new, ctx.workdir)}')
    return new


def check_inputs(ctx):
    """Record the files in input/ when there is no record or the import is
    due again; otherwise say so when they no longer match the record, which
    keeps naming what the MS was made from"""
    now = provenance.inputs(ctx)
    if not now:
        return              # nothing staged yet: prepwork has not run
    if ctx.inputs is None or not ctx.is_complete('importdata'):
        ctx.inputs = now
        return
    changed = provenance.changed_inputs(ctx.inputs, now)
    if changed:
        print(f'[pipeline] warning: {layout.INPUT}/ no longer matches what was imported: {", ".join(changed)}; '
              f'rerun with -f prepwork to take the files up')


def duration(seconds):
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}h{minutes:02d}m'
    return f'{minutes}m{secs:02d}s'


def subset_names(ctx, fields):
    """The names given to --fields as the MS has them; raises on one the
    schedule does not know (checked again against the data by applysplit,
    for a session prepwork has not read yet)"""
    names = []
    for name in fields:
        names.append(schedule.normalize(name))
    if os.path.exists(ctx.path(layout.SCHEDULE)):
        unknown = [name for name in names if schedule.info_of(ctx.schedule(), name) is None]
        if unknown:
            raise ValueError(f'--fields names no field of this session: {", ".join(unknown)}')
    return names


def main(workdir=None, restart=False, restart_from=None, fields=None):
    ctx = PipelineContext.load(workdir, restart=restart)
    start_log(ctx)
    ctx.field_subset = subset_names(ctx, fields) if fields else None
    if ctx.field_subset:
        print(f'[pipeline] field subset: {", ".join(ctx.field_subset)}')

    steps = ALL_STEPS
    if restart_from:
        if restart_from not in steps:
            raise ValueError(f'{restart_from!r} is not a step: {", ".join(steps)}')
        later = steps[steps.index(restart_from):]
        for name in later:
            ctx.status.pop(name, None)
            ctx.ran.pop(name, None)
        forget_products(ctx, later)
        print(f'[pipeline] restarting from {restart_from}')
    check_inputs(ctx)
    software = provenance.software()
    print(f'[pipeline] {provenance.describe(software)}')
    ctx.save()

    t_run = time.time()
    trial = []          # the steps a field subset run did for its fields only: run, not complete
    for name in steps:
        if ctx.is_complete(name):
            print(f'[pipeline] {name}: already complete, skipping')
            continue
        mod = importlib.import_module(f'brightpipe.steps.{name}')
        missing = [r for r in getattr(mod, 'REQUIRES', ()) if not ctx.is_complete(r) and r not in trial]
        if missing:
            raise RuntimeError(f'[pipeline] {name} needs {missing} complete first '
                               f'(status: {[s for s, v in ctx.status.items() if v]})')
        print(f'[pipeline] {name}: starting')
        t0 = time.time()
        mod.run(ctx)
        ctx.durations[name] = round(time.time() - t0, 1)
        if name in ('prepwork', 'importdata'):
            ctx.inputs = provenance.inputs(ctx)
        if ctx.field_subset and name in SUBSET_STEPS:
            trial.append(name)
            ctx.save()
        else:
            ctx.ran[name] = dict(software, finished=provenance.stamp())
            ctx.mark_complete(name)
        summary.write(ctx)
        print(f'[pipeline] {name}: done in {duration(ctx.durations[name])}')
    if trial:
        print(f'[pipeline] field subset run: {", ".join(trial)} did only {", ".join(ctx.field_subset)} '
              f'and stay open; a run without --fields does every field')
    elif ctx.field_subset:
        print('[pipeline] --fields changed nothing: no step that works field by field was due; name one with -f')
        ctx.field_subset = None
        ctx.save()
    done = sum(ctx.status.get(s, False) for s in steps)
    print(f'[pipeline] {ctx.session_name}: {done}/{len(steps)} steps '
          f'complete, this run {duration(time.time() - t_run)}')
    return ctx


if __name__ == '__main__':
    parser = ap.ArgumentParser()
    parser.add_argument('workdir', nargs='?', default=None, help='session directory (default: cwd)')
    parser.add_argument('-r', '--restart', action='store_true', help='ignore existing state.json (config.json is kept)')
    parser.add_argument('-f', '--from', dest='restart_from', default=None, help='rerun from this step onward')
    parser.add_argument('--fields', default=None,
                        help='comma-separated field names for a trial: applysplit, imaging and the catalog handle only these, '
                             'and are not marked complete')
    args = parser.parse_args()
    subset = args.fields.split(',') if args.fields else None
    main(workdir=args.workdir, restart=args.restart, restart_from=args.restart_from, fields=subset)
