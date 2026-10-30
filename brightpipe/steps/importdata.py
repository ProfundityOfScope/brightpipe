"""Imports the data into a single big fat MS file"""

import os
from glob import glob
import casatasks as ctasks

from .. import helpers
from .prepwork import IDI_DIR

# workdir-relative
MS_RAW = 'work/obs_raw.ms'
MS_AVG = 'work/obs.ms'


def run(ctx):
    cfg = ctx.config

    # The ANTAB fixes are done by hand on the idifits; don't import until
    # the session's config says they're in.
    cfg.require_antab_fixed()

    # Identify all idifits files
    idifits_paths = sorted(glob(os.path.join(ctx.path(IDI_DIR), '*.idifits')))
    if not idifits_paths:
        raise FileNotFoundError(f'no .idifits files in {ctx.path(IDI_DIR)}')

    ms_raw = ctx.path(MS_RAW)
    ms_avg = ctx.path(MS_AVG)

    # Import actual data, then chunk it down
    ctasks.rmtables(ms_raw)
    ctasks.rmtables(ms_avg)
    ctasks.importfitsidi(
        fitsidifile=idifits_paths,
        vis=ms_raw,
        constobsid=False,
        scanreindexgap_s=15.0
    )
    ctasks.split(
        vis=ms_raw,
        outputvis=ms_avg,
        datacolumn='data',
        width=cfg.chan_avg,
        timebin=cfg.time_avg
    )

    # Generate the listobs files for both
    ctasks.listobs(
        vis=ms_raw,
        listfile=ctx.path('work/support/lobs_raw.txt'),
        overwrite=True
    )
    ctasks.listobs(
        vis=ms_avg,
        listfile=ctx.path('work/support/lobs_avg.txt'),
        overwrite=True
    )

    # Ditch the big measurement set
    ctasks.rmtables(ms_raw)

    # Create initial flag states (something this importer doesn't do)
    ctasks.flagmanager(
        vis=ms_avg,
        mode='save',
        versionname='Original'
    )

    # Update the context, then start up the report history
    ctx.session_ms = MS_AVG
    ctx.save()
    helpers.write_flag_report(ctx, 'importdata')
