"""
Diagnostic plots for a session, one PNG each under plots/.

Each function takes paths and writes one figure; ``make_all(ctx)`` makes
whatever the current state allows, so it can be called from the CASA shell
on a half-finished run:

    from brightpipe.context import PipelineContext
    from brightpipe import plots
    plots.make_all(PipelineContext.load())

or ``python -m brightpipe.plots /path/to/session [plot names]``. Table reads
only; the only writes are the PNGs. The families live in ``calibration``,
``visibilities`` and ``images``; ``style`` holds the shared look.
"""

import os

from .. import layout, ms
from .calibration import (flag_waterfall, flag_occupancy, tsys_plot, accor_plot, bandpass_plot,
                          sbd_plot, fringe_plot, fringe_matrix, flags_by_scan)
from .visibilities import calibrator_vis, amp_vs_uvdist, field_antenna_matrix, weights_vs_time
from .images import image_quicklook, detections_sheet, rms_check, snr_hist

PLOT_DIR = layout.PLOTS


def _check_fields(ctx, sources):
    """The bandpass calibrator and the least and most flagged phase
    calibrators that still have data: the fields the vis_ plots show"""
    fields = []
    if ctx.bandpass:
        fields.extend(ctx.bandpass['fields'])
    phase = []
    for field in sources:
        if ctx.role(field) == 'phase_cal':
            flagged = max(e['flagged'] for e in sources[field].values())
            if flagged < 0.9:
                phase.append((flagged, field))
    phase.sort()
    picks = []
    if phase:
        picks.append(phase[0][1])
    if len(phase) > 1:
        picks.append(phase[-1][1])
    for field in picks:
        if field not in fields:
            fields.append(field)
    return fields


def make_all(ctx, which=None, flag_stage=None, flag_before='apriori'):
    """Make every plot the current state allows (or only ``which``). Returns
    the list of files written. Safe on a half-finished run. ``flag_stage``
    is the flag-report stage the by-scan plot shows against ``flag_before``
    (default: the last stage with per-scan data)."""
    from ..steps import calibratorsearch, globalfringefit   # here: the steps import this package
    os.makedirs(ctx.path(PLOT_DIR), exist_ok=True)
    cfg = ctx.config
    made = []

    def want(name):
        return which is None or name in which

    rep = ctx.path(layout.FLAG_REPORT)
    sid = ctx.session_code or ctx.session_id or ''
    t0 = (ctx.observation or {}).get('start_s')
    if want('flags_by_stage') and os.path.exists(rep):
        made.append(flag_waterfall(rep, ctx.path(PLOT_DIR, 'flags_by_stage.png'), subbands=cfg.subbands,
                                   title=f'{sid}: flagged fraction by stage, antenna and subband'))
    have_ms = ctx.session_ms and os.path.exists(ctx.ms)
    if want('flags_vs_time') and have_ms:
        made.append(flag_occupancy(ctx.ms, ctx.path(PLOT_DIR, 'flags_vs_time.png'), subbands=cfg.subbands, t0=t0,
                                   title=f'{sid}: flagged fraction per 30 s bin by antenna and subband'
                                         + (f' after {flag_stage}' if flag_stage else '')
                                         + ' (vertical lines: scan starts)'))
    tables = {c.name: ctx.path(c.table) for c in ctx.caltables}
    if want('tsys') and 'tsys' in tables and os.path.exists(tables['tsys']):
        made.append(tsys_plot(tables['tsys'], ctx.path(PLOT_DIR, 'tsys.png'), t0=t0,
                              title=f'{sid}: Tsys solutions; grey x = flagged'))
    if want('accor') and 'accor' in tables and os.path.exists(tables['accor']):
        made.append(accor_plot(tables['accor'], ctx.path(PLOT_DIR, 'accor.png'), t0=t0,
                               title=f'{sid}: autocorrelation normalisation; grey x = flagged'))
    if want('sbd') and 'sbd' in tables and os.path.exists(tables['sbd']):
        made.append(sbd_plot(tables['sbd'], ctx.path(PLOT_DIR, 'sbd.png'), minsnr=calibratorsearch.MINSNR,
                             title=f'{sid}: instrumental delay (scan {ctx.sbd_scan}, refant {ctx.refant})'))
    if want('bps') and 'bps' in tables and os.path.exists(tables['bps']):
        title = f'{sid}: bandpass'
        if ctx.bandpass:
            scans = ','.join(str(s) for s in ctx.bandpass['scans'])
            title += f" from scans {scans} on {', '.join(ctx.bandpass['fields'])}"
        made.append(bandpass_plot(tables['bps'], ctx.path(PLOT_DIR, 'bps.png'),
                                  edges=ctx.edges_flagged, title=title))
    scans = ms.scan_info(ctx.ms) if have_ms and (want('gff_matrix') or want('flags_by_scan')) else None
    if want('gff') and 'gff' in tables and os.path.exists(tables['gff']):
        made.append(fringe_plot(tables['gff'], ctx.path(PLOT_DIR, 'gff.png'), minsnr=globalfringefit.MINSNR, t0=t0,
                                title=f'{sid}: fringe-fit solutions relative to {ctx.refant}; grey x = no solution'))
    if want('gff_matrix') and 'gff' in tables and os.path.exists(tables['gff']):
        made.append(fringe_matrix(tables['gff'], ctx.path(PLOT_DIR, 'gff_matrix.png'), scans=scans,
                                  title=f'{sid}: fringe-fit solutions per antenna and scan (spws solved)'))
    if want('flags_by_scan') and os.path.exists(rep) and scans:
        roles = {s: 'science' if ctx.is_science(v['field']) else 'calibrator' for s, v in scans.items()}
        f = flags_by_scan(rep, ctx.path(PLOT_DIR, 'flags_by_scan.png'), after=flag_stage,
                          before=flag_before, scans=scans, roles=roles,
                          title=f'{sid}: flagged fraction by scan')
        if f:
            made.append(f)
    sources = ctx.sources
    if sources:
        def split_path(field, sb):
            e = sources.get(field, {}).get(sb)
            if e and os.path.exists(ctx.path(e['path'])):
                return ctx.path(e['path'])
            return None
        if want('vis_cal'):
            for field in _check_fields(ctx, sources):
                paths = {}
                for sb in cfg.subbands:
                    if split_path(field, sb):
                        paths[sb] = split_path(field, sb)
                if paths:
                    made.append(calibrator_vis(paths, ctx.path(PLOT_DIR, f'vis_{field}.png'), t0=t0,
                                               title=f'{sid} {field}: corrected visibilities, vector-averaged over channels'))
        if want('amp_uvdist'):
            splits = []
            for field in sorted(sources):
                if ctx.role(field) != 'amp_cal':
                    continue
                for sb in cfg.subbands:
                    e = sources[field].get(sb)
                    if split_path(field, sb) and e['flagged'] < 1:
                        splits.append((field, sb, split_path(field, sb)))
            if splits:
                made.append(amp_vs_uvdist(splits, ctx.path(PLOT_DIR, 'amp_uvdist.png'),
                                          title=f'{sid}: amplitude calibrators, vector-averaged amplitude per baseline and scan'))
        if want('field_matrix'):
            made.append(field_antenna_matrix(sources, ctx.path(PLOT_DIR, 'field_matrix.png'),
                                             title=f'{sid}: flagged fraction per field and antenna after calibration (orange: calibrators)'))
    if want('weights') and have_ms:
        made.append(weights_vs_time(ctx.ms, ctx.path(PLOT_DIR, 'weights.png'), subbands=cfg.subbands, t0=t0,
                                    title=f'{sid}: visibility weights per antenna and scan after applycal'))
    for m in made:
        print(f'[plots] {os.path.relpath(m, ctx.workdir)}')
    return made


ALL_PLOTS = ('flags_by_stage', 'flags_vs_time', 'tsys', 'accor', 'sbd', 'gff', 'gff_matrix', 'flags_by_scan', 'bps',
             'vis_cal', 'amp_uvdist', 'field_matrix', 'weights')
