"""
Flag the averaged MS before anything is solved on it: quack at both ends of
every scan, the manual_flags of the config, then tfcrop. Each stage is saved
as a flag version and written to the flag report; the solve steps start from
the last one.
"""

REQUIRES = ('importdata',)                  # steps that must be complete first
FLAG_STAGES = ('quack', 'manual', 'tfcrop')   # flag-report stages this step writes

import os
import casatasks as ctasks

from .. import flags
from .. import layout
from .. import plots

MANUAL_LIST = layout.report('manual_flags.txt')
FLAG_VERSION = 'tfcrop'                          # the flags every solve step starts from


def run(ctx):
    vis = ctx.ms

    # A rerun starts from the import state: back to 'Original', every later
    # version deleted
    flags.restore_flags(vis, 'Original')
    for name in flags.flag_versions(vis):
        if name != 'Original':
            ctasks.flagmanager(vis=vis, mode='delete', versionname=name)
    flags.drop_flag_stages(ctx, FLAG_STAGES)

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
    flags.save_flags(vis, 'quack')
    flags.write_flag_report(ctx, 'quack')

    # Hand-written flags from config (ops-log problems with no online flag,
    # e.g. BR's 7 GHz LO fault in BB435O)
    listfile = ctx.path(MANUAL_LIST)
    if os.path.exists(listfile):
        os.remove(listfile)          # never leave last run's list behind
    if ctx.config.manual_flags:
        os.makedirs(os.path.dirname(listfile), exist_ok=True)
        with open(listfile, 'w', encoding='utf-8') as f:
            f.write('\n'.join(ctx.config.manual_flags) + '\n')
        ctasks.flagdata(vis=vis, mode='list', inpfile=listfile, flagbackup=False)
        flags.save_flags(vis, 'manual')
        flags.write_flag_report(ctx, 'manual')
        print(f'[flagging] {len(ctx.config.manual_flags)} manual flag command(s) applied')

    # Automated flagging
    ctasks.flagdata(
        vis=vis,
        mode='tfcrop',
        timecutoff=4.0,
        freqcutoff=4.0,
        flagbackup=False
    )
    flags.save_flags(vis, FLAG_VERSION)
    flags.write_flag_report(ctx, 'tfcrop')

    ctx.save()
    plots.make_all(ctx, which=['flags_by_stage', 'flags_vs_time'])
