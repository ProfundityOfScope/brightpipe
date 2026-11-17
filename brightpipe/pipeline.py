"""
Run the steps listed in a session's config.json that are not complete yet.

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

from brightpipe import flags, layout, summary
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


def start_log(ctx):
    """Send the CASA log of this run to logs/ instead of the current directory"""
    try:
        from casatasks import casalog
    except ImportError:          # the CASA-free checks
        return None
    os.makedirs(ctx.path(layout.LOGS), exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    new = ctx.path(layout.LOGS, f'casa-{stamp}.log')
    old = casalog.logfile()
    casalog.setlogfile(new)
    # the log CASA opened at import holds only its banner; drop it
    if old and os.path.exists(old) and os.path.getsize(old) < 50000:
        os.remove(old)
    print(f'[pipeline] CASA log: {os.path.relpath(new, ctx.workdir)}')
    return new


def duration(seconds):
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}h{minutes:02d}m'
    return f'{minutes}m{secs:02d}s'


def main(workdir=None, restart=False, restart_from=None, fields=None):
    ctx = PipelineContext.load(workdir, restart=restart)
    ctx.config.validate()
    start_log(ctx)
    ctx.field_subset = list(fields) if fields else None
    if ctx.field_subset:
        print(f'[pipeline] field subset: {", ".join(ctx.field_subset)}')

    steps = ctx.config.steps
    if restart_from:
        if restart_from not in steps:
            raise ValueError(f'{restart_from!r} is not in config.steps {steps}')
        later = steps[steps.index(restart_from):]
        for name in later:
            ctx.status.pop(name, None)
        forget_products(ctx, later)
        print(f'[pipeline] restarting from {restart_from}')
    ctx.save()

    t_run = time.time()
    for name in steps:
        if ctx.is_complete(name):
            print(f'[pipeline] {name}: already complete, skipping')
            continue
        mod = importlib.import_module(f'brightpipe.steps.{name}')
        missing = [r for r in getattr(mod, 'REQUIRES', ()) if not ctx.is_complete(r)]
        if missing:
            raise RuntimeError(f'[pipeline] {name} needs {missing} complete first '
                               f'(status: {[s for s, v in ctx.status.items() if v]})')
        print(f'[pipeline] {name}: starting')
        t0 = time.time()
        mod.run(ctx)
        ctx.durations[name] = round(time.time() - t0, 1)
        ctx.mark_complete(name)
        summary.write(ctx)
        print(f'[pipeline] {name}: done in {duration(ctx.durations[name])}')
    done = sum(ctx.status.get(s, False) for s in steps)
    print(f'[pipeline] {ctx.session_id or os.path.basename(ctx.workdir)}: {done}/{len(steps)} steps '
          f'complete, this run {duration(time.time() - t_run)}')
    return ctx


if __name__ == '__main__':
    parser = ap.ArgumentParser()
    parser.add_argument('workdir', nargs='?', default=None, help='session directory (default: cwd)')
    parser.add_argument('-r', '--restart', action='store_true', help='ignore existing state.json (config.json is kept)')
    parser.add_argument('-f', '--from', dest='restart_from', default=None, help='rerun from this step onward')
    parser.add_argument('--fields', default=None,
                        help='comma-separated field names; applysplit, imaging and the catalog handle only these')
    args, _ = parser.parse_known_args()
    subset = args.fields.split(',') if args.fields else None
    main(workdir=args.workdir, restart=args.restart, restart_from=args.restart_from, fields=subset)
