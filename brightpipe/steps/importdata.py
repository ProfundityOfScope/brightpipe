"""Imports the data into a single big fat MS file"""

import os
from glob import glob
import casatools as ctools
import casatasks as ctasks

from .. import helpers
from .. import schedule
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

    # Every field with data must be one the schedule explains
    check_fields(ctx, ms_avg)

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


def check_fields(ctx, vis, max_sep_arcsec=1.0):
    """Raise if the MS has a field with data that neither the schedule
    (ctx.fields) nor config.field_roles explains; warn when a field's phase
    center is more than ``max_sep_arcsec`` from the key-file position."""
    msmd = ctools.msmetadata()
    qa = ctools.quanta()
    msmd.open(vis)
    try:
        ids = sorted(set(msmd.fieldsforscans(msmd.scannumbers())))
        names = list(msmd.namesforfields(ids))
        centers = {}
        for i, n in zip(ids, names):
            pc = msmd.phasecenter(i)
            centers[n] = (qa.convert(pc['m0'], 'deg')['value'] % 360,
                          qa.convert(pc['m1'], 'deg')['value'])
    finally:
        msmd.close()

    bad = schedule.unexplained_fields(ctx.fields, names, ctx.config.field_roles)
    if bad:
        raise RuntimeError(
            f'[importdata] fields with data that the schedule does not explain: '
            f'{bad}. Add them to config.field_roles (science/amp_cal/phase_cal) '
            f'or fix the key file, then rerun.')
    for n, (ra, dec) in centers.items():
        info = schedule.info_of(ctx.fields, n)
        if info is None or info['ra'] is None:
            continue   # explained by an override only, or no catalog position
        sep = schedule.separation_arcmin(ra, dec, info['ra'], info['dec']) * 60.0
        if sep > max_sep_arcsec:
            print(f'[importdata] warning: {n} phase center is {sep:.1f}" from '
                  f'the key-file position')
    roles = [ctx.role(n) for n in names]
    print(f'[importdata] {len(names)} fields with data: '
          f'{roles.count(schedule.SCIENCE)} science, '
          f'{roles.count(schedule.AMP_CAL)} amplitude cal, '
          f'{roles.count(schedule.PHASE_CAL)} phase cal')
