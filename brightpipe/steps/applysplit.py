"""
Apply calibration, flag a bit, and split things out.

This file is going to apply all the prior calibrations we've generated, then
do some final flagging, before splitting out the files in preparation for the
imaging run and potentially self-calibration.

Paths recorded in ctx.sources are workdir-relative; use ctx.path() on them.
"""

import os
import numpy as np
import casatools as ctools
import casatasks as ctasks

from .. import helpers
from .. import schedule

RESULTS = 'results'   # workdir-relative


def source_dir(field, subband):
    """Workdir-relative results directory for a (field, subband)"""
    return os.path.join(RESULTS, field, subband)


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config

    # --- Apply the full calibration!
    ctasks.applycal(
        vis=vis,
        parang=True,
        **ctx.apply_args()
    )

    # --- Flag corrected data, fairly conservatively
    ctasks.flagdata(
        vis=vis,
        mode='rflag',
        datacolumn='corrected',
        action='apply',
        flagbackup=False
    )
    ctasks.flagmanager(vis=vis, mode='save', versionname='postcal')

    # --- Enumerate fields from MS
    msmd = ctools.msmetadata()
    msmd.open(vis)
    try:
        field_ids = msmd.fieldsforscans(msmd.scannumbers())
        fields = sorted(set(msmd.namesforfields(field_ids)))
    finally:
        msmd.close()

    # --- Split every (field, subband), measure, record
    su = ctools.synthesisutils()
    ctx.sources = {}
    for field in fields:
        is_cal = not ctx.is_science(field)
        info = ctx.field_info(field) or {}
        offset = info.get('pointing_offset_arcmin')
        ctx.sources[field] = {}

        for subband, spw in cfg.subbands.items():
            sdir_rel = source_dir(field, subband)
            outvis_rel = os.path.join(sdir_rel, f'{field}.ms')
            outvis = ctx.path(outvis_rel)
            os.makedirs(ctx.path(sdir_rel), exist_ok=True)

            ctasks.rmtables(outvis)
            ctasks.split(
                vis=vis,
                outputvis=outvis,
                field=field,
                antenna='*&*',
                spw=spw
            )

            flagged = helpers.flag_fraction(outvis)
            ra, dec = _phasecenter(outvis)
            mean_freq = float(np.mean(_frequencies(outvis)))

            # Fully flagged splits have no baselines to size a cell from;
            # imaging skips them anyway.
            cell = _cell_mas(outvis, cfg) if flagged < 1.0 else None
            if cell is None:
                imsize = None
            elif is_cal:
                imsize = cfg.cal_imsize
            else:
                imsize = su.getOptimumSize(int(cfg.target_fov_mas / cell))

            ctx.sources[field][subband] = {
                'field': field,
                'subband': subband,
                'ra': ra,
                'dec': dec,
                'freq': mean_freq,
                'path': outvis_rel,
                'dir': sdir_rel,
                'is_cal': is_cal,
                # from the schedule (key file); pb_gain is informational
                'pointing': info.get('pointing'),
                'vlass': info.get('vlass'),
                'pointing_offset_arcmin': offset,
                'pb_gain': (schedule.pb_gain(offset, mean_freq)
                            if offset is not None else None),
                'duplicate_of': info.get('duplicate_of'),
                'cell': f'{cell}mas' if cell is not None else None,
                'imsize': int(imsize) if imsize is not None else None,
                'flagged': float(flagged),
                # primary imaging stuff
                'image_prefix': None,
                'fits': None,
                'residual': None,
                # later used by self-cal if needed
                'selfcal': None,
                'transfer': None
            }

    ctx.save()


def _phasecenter(vis, field_id=0):
    msmd = ctools.msmetadata()
    msmd.open(vis)
    try:
        pc = msmd.phasecenter(field_id)
    finally:
        msmd.close()
    qa = ctools.quanta()
    ra = qa.convert(pc['m0'], 'deg')['value'] % 360
    dec = qa.convert(pc['m1'], 'deg')['value']
    return float(ra), float(dec)


def _frequencies(vis):
    msmd = ctools.msmetadata()
    msmd.open(vis)
    try:
        freqs = np.array([msmd.meanfreq(i) for i in range(msmd.nspw())])
    finally:
        msmd.close()
    return freqs


def _cell_mas(vis, cfg):
    """Image cell size (mas) from the longest unflagged projected baseline:
    beam ~ beam_factor * lambda / B_max, cell = beam / pixels_per_beam.
    Returns None if nothing is unflagged."""
    tb = ctools.table()
    tb.open(vis)
    try:
        flag = tb.getcol('FLAG')
        good = ~np.all(flag, axis=(0, 1))
        if not good.any():
            return None
        uv = tb.getcol('UVW')[:2, good]
        max_bl = np.max(np.hypot(uv[0], uv[1]))
    finally:
        tb.close()

    freqs = _frequencies(vis)
    beam_rad = cfg.beam_factor * (2.99792458e8 / freqs) / max_bl
    cell_mas = beam_rad / cfg.pixels_per_beam * 2.06264806e8   # rad -> mas
    return float(np.round(np.mean(cell_mas), 2))
