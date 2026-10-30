"""Flags the newly imported data"""

import casatasks as ctasks

from .. import helpers


def run(ctx):
    vis = ctx.ms

    # Check if we need to revert flags
    versions = ctasks.flagmanager(vis=vis, mode='list') or {}
    names = {v['name'] for k, v in versions.items() if isinstance(k, int)}

    # We want only "MS" and "Original"
    ctasks.flagmanager(vis=vis, mode='restore', versionname='Original')
    for name in names - {'Original'}:
        ctasks.flagmanager(vis=vis, mode='delete', versionname=name)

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
