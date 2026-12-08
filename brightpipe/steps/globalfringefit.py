"""
Global fringe fit on every calibrator scan: one solve per subband with
combine='spw', bounded delay and rate search, applied with interp='linear'.
The solve was settled by A/B on BB435O, the interpolation by the phase test
of 2026-12-07: applied nearest, one applycal over all spws put the first half
of the first target scan after a calibrator scan 153 s off in rate phase.
"""

REQUIRES = ('calibratorsearch',)           # steps that must be complete first
CALTABLES = ('gff',)                        # registered here; dropped on a rerun from this step
FLAG_STAGES = ('fringefitting',)            # flag-report stages this step writes
APPLIED = ('accor', 'gcal', 'tsys', 'sbd')  # tables pre-applied to the solve

import os
import casatasks as ctasks

from .. import flags, layout, ms, plots
from ..context import CalTable
from ..ms import spw_ids
from . import flagging
from .calibratorsearch import refant_priority

GFF_FILE = layout.caltable('gff')
GFF_INTERP = 'linear'                   # how the table is applied downstream: between the bracketing scans
MINSNR = 5.0
DELAY_WINDOW_NS = [-20.0, 20.0]         # fringefit takes the delay window in ns
RATE_WINDOW_PS = [-20.0, 20.0]          # ps/s here; fringefit wants s/s, see search_windows


def subband_spwmap(subbands, nspw):
    """spwmap for a table solved with combine='spw' per subband: every spw
    points at the first spw of its subband (where fringefit writes the
    combined solution); spws outside any subband map to themselves."""
    spwmap = list(range(nspw))
    for sel in subbands.values():
        ids = spw_ids(sel)
        for i in ids:
            spwmap[i] = min(ids)
    return spwmap


def search_windows():
    """delaywindow in ns as written; ratewindow converted from ps/s to CASA's s/s."""
    return {'delaywindow': list(DELAY_WINDOW_NS),
            'ratewindow': [r * 1e-12 for r in RATE_WINDOW_PS]}


def solution_summary(table, scans, ctx):
    """Fraction of solutions kept per antenna, and the calibrator scans
    that kept less than half of theirs, with the science scans beside them"""
    with ms.open_table(table) as tb:
        scan = tb.getcol('SCAN_NUMBER')
        ant = tb.getcol('ANTENNA1')
        flagged = tb.getcol('FLAG').all(axis=(0, 1))
    with ms.open_table(os.path.join(table, 'ANTENNA')) as tb:
        names = list(tb.getcol('NAME'))
    kept = {}
    for a in sorted(set(ant.tolist())):
        mine = ant == a
        kept[str(names[a])] = round(float((~flagged[mine]).mean()), 3)
    order = sorted(scans)
    weak = []
    for s in sorted(set(scan.tolist())):
        fraction = float((~flagged[scan == s]).mean())
        if fraction >= 0.5:
            continue
        i = order.index(int(s))
        neighbors = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(order) and ctx.is_science(scans[order[j]]['field']):
                neighbors.append(f'{order[j]} ({scans[order[j]]["field"]})')
        weak.append({'scan': int(s), 'field': scans[int(s)]['field'], 'solved': round(fraction, 2),
                     'science_neighbors': neighbors})
    return {'solved_fraction': kept, 'weak_scans': weak}


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    gff = ctx.path(GFF_FILE)
    # Solve on the flagging step's flags, whatever a later step left behind
    flags.restore_flags(vis, flagging.FLAG_VERSION)

    # pick out calibrator fields
    with ms.open_msmd(vis) as msmd:
        field_names = msmd.fieldnames()
        present_antennas = msmd.antennanames()
        nspw = msmd.nspw()
    cal_names = ','.join(f for f in field_names if ctx.is_calibrator(f))

    ants_str = refant_priority(ctx.refant, present_antennas)

    common = dict(
        vis=vis,
        caltable=gff,
        field=cal_names,
        solint='inf',
        refant=ants_str,
        minsnr=MINSNR,
        zerorates=False,
        globalsolve=True,
        parang=True,
        **search_windows(),
        **ctx.apply_args(include=APPLIED)
    )

    # one solve per subband, its spws as a single band
    ctasks.rmtables(gff)
    for sb, spw in cfg.subbands.items():
        print(f'[gff] subband {sb} (spw {spw}), combine=spw')
        ctasks.fringefit(spw=spw, combine='spw', append=os.path.exists(gff), **common)

    ctx.register(CalTable(GFF_FILE, GFF_INTERP, subband_spwmap(cfg.subbands, nspw), 'gff'))
    ctx.fringefit = solution_summary(gff, ms.scan_info(vis), ctx)
    for w in ctx.fringefit['weak_scans']:
        print(f"[gff] scan {w['scan']} ({w['field']}): {w['solved']:.0%} of solutions kept; "
              f"science scans beside it: {', '.join(w['science_neighbors']) or 'none'}")
    ctx.save()

    flags.probe_cal_flags(ctx, 'fringefitting')
    plots.make_all(ctx, which=['gff', 'gff_matrix', 'flags_by_scan', 'flags_by_stage'],
                   flag_stage='fringefitting')
