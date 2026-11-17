"""
Apply the calibration, flag the corrected data lightly, and split every
(field, subband) into its own MS under splits/, recording per split what
imaging and the catalog need. Paths in ctx.sources are session-relative.
"""

REQUIRES = ('bandpass',)               # steps that must be complete first
FLAG_STAGES = ('applycal', 'rflag')    # flag-report stages this step writes

import os
import numpy as np
import casatools as ctools
import casatasks as ctasks

from .. import flags, layout, ms, plots
from .. import schedule
from . import bandpass
from .imaging import clear_products


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config

    # Start from the flags the bandpass step left, so a rerun is repeatable
    flags.restore_flags(vis, bandpass.FLAG_VERSION)

    # --- Apply the full calibration!
    ctasks.applycal(
        vis=vis,
        parang=True,
        flagbackup=False,
        **ctx.apply_args()
    )
    flags.save_flags(vis, 'applycal')
    flags.write_flag_report(ctx, 'applycal')

    # --- Flag corrected data, fairly conservatively. No flag extension: it
    # would flag a whole scan once half of it is, and the nearest-interpolated
    # fringe fit flags exactly half a scan when one bracketing solution failed.
    ctasks.flagdata(
        vis=vis,
        mode='rflag',
        datacolumn='corrected',
        extendflags=False,
        action='apply',
        flagbackup=False
    )
    flags.save_flags(vis, 'postcal')
    flags.write_flag_report(ctx, 'rflag')

    # --- Enumerate fields from MS
    with ms.open_msmd(vis) as msmd:
        field_ids = msmd.fieldsforscans(msmd.scannumbers())
        fields = sorted(set(msmd.namesforfields(field_ids)))
    fields = [f for f in fields if ctx.wanted(f)]

    # --- Split every (field, subband), measure, record
    os.makedirs(ctx.path(layout.SPLITS), exist_ok=True)
    ctx.sources = {}
    for field in fields:
        is_cal = not ctx.is_science(field)
        info = ctx.field_info(field) or {}
        offset = info.get('pointing_offset_arcmin')
        ctx.sources[field] = {}

        for subband, spw in cfg.subbands.items():
            outvis_rel = layout.split_ms(field, subband)
            outvis = ctx.path(outvis_rel)

            ctasks.rmtables(outvis)
            clear_products(ctx.path(layout.image_prefix(field, subband)))   # last run's images
            ctasks.split(
                vis=vis,
                outputvis=outvis,
                field=field,
                antenna='*&*',
                spw=spw
            )

            flagged = flags.flag_fraction(outvis)
            stats = _noise_stats(outvis)
            ra, dec = _phasecenter(outvis)
            mean_freq = float(np.mean(_frequencies(outvis)))

            ctx.sources[field][subband] = {
                'field': field,
                'subband': subband,
                'ra': ra,
                'dec': dec,
                'freq': mean_freq,
                'path': outvis_rel,
                'is_cal': is_cal,
                # from the schedule (key file); pb_gain is informational
                'pointing': info.get('pointing'),
                'vlass': info.get('vlass'),
                'pointing_offset_arcmin': offset,
                'pb_gain': (schedule.pb_gain(offset, mean_freq)
                            if offset is not None else None),
                'duplicate_of': info.get('duplicate_of'),
                'flagged': float(flagged),
                'ant_flagged': stats['ant_flagged'],
                # expected natural-weighting image rms, and the coherent flux
                # and SNR at the phase centre (Jy); a pre-imaging indicator
                'rms_natural': stats['rms_natural'],
                'rms_optimal': stats['rms_optimal'],
                'flux_center': stats['flux_center'],
                'snr_center': stats['snr_center'],
            }

    ctx.save()
    plots.make_all(ctx, which=['flags_by_stage', 'flags_vs_time', 'flags_by_scan', 'vis_cal',
                               'amp_uvdist', 'field_matrix', 'weights'], flag_stage='rflag')


def _noise_stats(vis):
    """Flagged fraction per antenna; the natural-weighting image rms expected
    from the data, with the noise of each baseline and spw taken from
    differences of consecutive integrations so a source does not count; the
    rms optimal weights would give (natural / optimal well above 1 means an
    antenna's weights are wrong); and the coherent flux and SNR at the phase
    centre. Jy, like the data."""
    with ms.open_table(vis) as tb:
        a1 = tb.getcol('ANTENNA1')
        a2 = tb.getcol('ANTENNA2')
        dd = tb.getcol('DATA_DESC_ID')
        time = tb.getcol('TIME')
        interval = tb.getcol('INTERVAL')
        weight = tb.getcol('WEIGHT')[0]
        data = tb.getcol('DATA')[0]          # (chan, row), one polarisation
        flag = tb.getcol('FLAG')[0]
    with ms.open_table(os.path.join(vis, 'ANTENNA')) as tb:
        names = tb.getcol('NAME')

    ant_flagged = {}
    for i, name in enumerate(names):
        rows = (a1 == i) | (a2 == i)
        if rows.any():
            ant_flagged[name] = float(flag[:, rows].mean())

    sigma = np.full(a1.size, np.nan)       # per-component noise of each row
    for key in set(zip(a1.tolist(), a2.tolist(), dd.tolist())):
        rows = np.where((a1 == key[0]) & (a2 == key[1]) & (dd == key[2]))[0]
        rows = rows[np.argsort(time[rows])]
        first, second = rows[:-1], rows[1:]
        adjacent = (time[second] - time[first]) < 1.5 * interval[first]
        pair_ok = ~flag[:, first] & ~flag[:, second] & adjacent[None, :]
        diff = (data[:, second] - data[:, first])[pair_ok]
        if diff.size >= 8:
            sigma[rows] = np.sqrt(np.mean(np.abs(diff) ** 2) / 4)

    ok = ~flag & np.isfinite(sigma)[None, :]
    stats = {'ant_flagged': ant_flagged, 'rms_natural': None, 'rms_optimal': None,
             'flux_center': None, 'snr_center': None}
    if ok.any():
        w = np.broadcast_to(weight[None, :], data.shape)[ok]
        s = np.broadcast_to(sigma[None, :], data.shape)[ok]
        rms = float(np.sqrt(np.sum(w ** 2 * s ** 2)) / np.sum(w))
        optimal = float(1.0 / np.sqrt(np.sum(1.0 / s ** 2)))
        flux = float(np.abs(np.sum(w * data[ok])) / np.sum(w))
        stats.update({'rms_natural': rms, 'rms_optimal': optimal, 'flux_center': flux,
                      'snr_center': flux / rms})
    return stats


def _phasecenter(vis, field_id=0):
    with ms.open_msmd(vis) as msmd:
        pc = msmd.phasecenter(field_id)
    qa = ctools.quanta()
    ra = qa.convert(pc['m0'], 'deg')['value'] % 360
    dec = qa.convert(pc['m1'], 'deg')['value']
    return float(ra), float(dec)


def _frequencies(vis):
    with ms.open_msmd(vis) as msmd:
        freqs = np.array([msmd.meanfreq(i) for i in range(msmd.nspw())])
    return freqs
