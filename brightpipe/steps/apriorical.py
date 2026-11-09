"""Perform the basic calibrations"""

REQUIRES = ('fixgains', 'flagging')   # steps that must be complete before this one runs

import casatasks as ctasks

from .. import helpers
from .. import plots
from ..context import CalTable

# workdir-relative
ACCOR_FILE = 'work/calibration/cal.acc'
GCAL_FILE = 'work/calibration/cal.gcal'
TSYS_FILE = 'work/calibration/cal.tsys'


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config

    # Generate ACCOR and smooth #
    accor = ctx.path(ACCOR_FILE)
    ctasks.rmtables(accor)
    ctasks.accor(
        vis=vis,
        caltable=accor,
        solint='30s'
    )
    ctasks.smoothcal(
        vis=vis,
        tablein=accor,
        smoothtime=cfg.cal_smooth_time
    )
    ctx.register(CalTable(ACCOR_FILE, 'nearest', [], 'accor'))

    # Generate GCAL #
    gcal = ctx.path(GCAL_FILE)
    ctasks.rmtables(gcal)
    ctasks.gencal(
        vis=vis,
        caltable=gcal,
        caltype='gc'
    )
    ctx.register(CalTable(GCAL_FILE, 'nearest', [], 'gcal'))

    # Generate TSYS #
    tsys = ctx.path(TSYS_FILE)
    ctasks.rmtables(tsys)
    ctasks.gencal(
        vis=vis,
        caltable=tsys,
        caltype='tsys',
        uniform=False
    )
    if cfg.tsys_clip:
        # Tsys outside the range -> solution flagged -> that data flagged at
        # applycal. Catches 999.9 fills and LO-fault values.
        lo, hi = cfg.tsys_clip
        ctasks.flagdata(vis=tsys, mode='clip', clipminmax=[float(lo), float(hi)],
                        datacolumn='FPARAM', flagbackup=False)
        print(f'[apriorical] Tsys solutions outside [{lo}, {hi}] K flagged in {TSYS_FILE}')
    ctx.register(CalTable(TSYS_FILE, 'nearest,nearest', [], 'tsys'))

    helpers.probe_cal_flags(ctx, 'apriori')
    plots.make_all(ctx, which=['flags_by_stage', 'tsys', 'accor'])
