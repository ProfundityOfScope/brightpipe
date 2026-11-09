"""Perform the bandpass and ACSCL calibration"""

REQUIRES = ('globalfringefit',)   # steps that must be complete before this one runs

import numpy as np
import casatasks as ctasks

from .. import helpers
from ..context import CalTable

# workdir-relative
BPS_FILE = 'work/calibration/cal.bps'
ACSCL_FILE = 'work/calibration/cal.acscl'


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config

    # --- Bandpass, using SBD test
    bps = ctx.path(BPS_FILE)
    ctasks.rmtables(bps)
    ctasks.bandpass(
        vis=vis,
        caltable=bps,
        scan=ctx.sbd_scan,
        solint='inf',
        refant=ctx.refant,
        solnorm=True,
        bandtype='B',
        parang=True,
        **ctx.apply_args()
    )
    ctx.register(CalTable(BPS_FILE, 'linear,linear', [], 'bps'))

    # --- Flag band edges
    with helpers.open_msmd(vis) as msmd:
        n_chan = msmd.nchan(0)
    edge = int(2**np.floor(np.log2(0.1*n_chan)))
    ctx.edges_flagged = f'*:0~{edge-1};{n_chan-edge}~{n_chan-1}'

    ctasks.flagdata(
        vis=vis,
        mode='manual',
        spw=ctx.edges_flagged,
        flagbackup=False
    )
    ctasks.flagmanager(vis=vis, mode='save', versionname='edges')

    # --- ACSCL: autocorr amplitude, excluding some caltables
    acscl = ctx.path(ACSCL_FILE)
    ctasks.rmtables(acscl)
    ctasks.accor(
        vis=vis,
        caltable=acscl,
        solint='2min',
        **ctx.apply_args(exclude=('gcal', 'tsys'))
    )
    ctasks.smoothcal(
        vis=vis,
        tablein=acscl,
        smoothtime=cfg.cal_smooth_time
    )
    ctx.register(CalTable(ACSCL_FILE, 'nearest', [], 'acscl'))
    ctx.save()

    # --- Probe flags
    helpers.probe_cal_flags(ctx, 'bandpass')
