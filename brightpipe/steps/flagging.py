"""Flags the newly imported data"""

REQUIRES = ('importdata',)   # steps that must be complete before this one runs

import os
import casatasks as ctasks

from .. import helpers
from .. import plots

MANUAL_LIST = 'work/support/manual_flags.txt'   # workdir-relative


def run(ctx):
    vis = ctx.ms

    # Check if we need to revert flags
    versions = ctasks.flagmanager(vis=vis, mode='list') or {}
    names = {v['name'] for k, v in versions.items() if isinstance(k, int)}

    # We want only "MS" and "Original"; a rerun starts from the import state
    ctasks.flagmanager(vis=vis, mode='restore', versionname='Original')
    for name in names - {'Original'}:
        ctasks.flagmanager(vis=vis, mode='delete', versionname=name)
    helpers.drop_flag_stages(ctx, ['quack', 'manual', 'tfcrop'])

    # Quack. Flagging the first and last few seconds of each scan.
    ctasks.flagdata(
        vis=vis,
        mode='quack',
        quackinterval=2.0,
        quackmode='beg',
        flagbackup=False
    )
    ctasks.flagdata(
        vis=vis,
        mode='quack',
        quackinterval=2.0,
        quackmode='endb',
        flagbackup=False
    )
    ctasks.flagmanager(
        vis=vis,
        mode='save',
        versionname='quack'
    )
    helpers.write_flag_report(ctx, 'quack')

    # Hand-written flags from config (ops-log problems with no online flag,
    # e.g. BR's 7 GHz LO fault in BB435O)
    if ctx.config.manual_flags:
        listfile = ctx.path(MANUAL_LIST)
        os.makedirs(os.path.dirname(listfile), exist_ok=True)
        with open(listfile, 'w', encoding='utf-8') as f:
            f.write('\n'.join(ctx.config.manual_flags) + '\n')
        ctasks.flagdata(vis=vis, mode='list', inpfile=listfile, flagbackup=False)
        ctasks.flagmanager(vis=vis, mode='save', versionname='manual')
        helpers.write_flag_report(ctx, 'manual')
        print(f'[flagging] {len(ctx.config.manual_flags)} manual flag command(s) applied')

    # Automated flagging
    ctasks.flagdata(
        vis=vis,
        mode='tfcrop',
        timecutoff=4.0,
        freqcutoff=4.0,
        flagbackup=False
    )
    ctasks.flagmanager(
        vis=vis,
        mode='save',
        versionname='tfcrop'
    )
    helpers.write_flag_report(ctx, 'tfcrop')

    ctx.save()
    plots.make_all(ctx, which=['flags_by_stage', 'flags_vs_time'])
