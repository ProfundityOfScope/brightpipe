"""
Bandpass on amplitude-calibrator scans picked from the fringe-fit table
(only scans where every antenna present has its own solution), band-edge
flags, then the autocorrelation rescaling (ACSCL).
"""

REQUIRES = ('globalfringefit',)                   # steps that must be complete first
CALTABLES = ('bps', 'acscl')                       # registered here; dropped on a rerun from this step
FLAG_STAGES = ('bandpass',)                        # flag-report stages this step writes
APPLIED = ('accor', 'gcal', 'tsys', 'sbd', 'gff')  # tables pre-applied to the bandpass solve
ACSCL_APPLIED = ('accor', 'bps')                   # no amplitude scale; sbd and gff are pure phase on
                                                   # autocorrelations and would only carry their flags

import numpy as np
import casatasks as ctasks

from .. import flags, layout, ms, plots
from ..context import CalTable
from . import apriorical, flagging
from .calibratorsearch import refant_priority

BPS_FILE = layout.caltable('bps')
ACSCL_FILE = layout.caltable('acscl')
FLAG_VERSION = 'edges'   # the flags applysplit starts from


def find_candidates(ctx, gff_table, scans):
    """Amplitude-calibrator scans on which every antenna present has its own
    fringe-fit solution in every subband. A unit is (antenna, spw); returns
    ({scan: (field, solved units, snr)}, the units solved on any scan)."""
    with ms.open_table(gff_table) as tb:
        scan = tb.getcol('SCAN_NUMBER')
        ant = tb.getcol('ANTENNA1')
        ref = tb.getcol('ANTENNA2')
        spw = tb.getcol('SPECTRAL_WINDOW_ID')
        snr = tb.getcol('SNR')[0, 0]
        flagged = tb.getcol('FLAG').all(axis=(0, 1))
    solved = {}
    snrs = {}
    for i in range(scan.size):
        if flagged[i]:
            continue
        s = int(scan[i])
        solved.setdefault(s, set()).add((int(ant[i]), int(spw[i])))
        if ant[i] != ref[i]:          # the refant's own row carries a sentinel SNR
            snrs.setdefault(s, []).append(float(snr[i]))
    live = set()
    for units in solved.values():
        live |= units
    heads = sorted(set(spw.tolist()))     # the GFF table has one spw per subband

    candidates = {}
    for s, units in solved.items():
        if ctx.role(scans[s]['field']) != 'amp_cal':
            continue
        wanted = set()
        for a in scans[s]['ants']:
            for h in heads:
                if (a, h) in live:
                    wanted.add((a, h))
        if wanted <= units:
            candidates[s] = (scans[s]['field'], units, float(np.median(snrs[s])))
    return candidates, live


def pick_scans(candidates, needed):
    """Every scan of the field that covers most of ``needed``, then one extra
    scan at a time for what is still uncovered. ``candidates`` is
    {scan: (field, solved units, snr)}; returns (scans, uncovered units)."""
    by_field = {}
    for scan, (field, units, snr) in candidates.items():
        by_field.setdefault(field, []).append(scan)

    def covered(scans):
        units = set()
        for s in scans:
            units |= candidates[s][1]
        return units

    def field_score(field):
        scans = by_field[field]
        snr_sum = sum(candidates[s][2] for s in scans)
        return (len(covered(scans) & needed), len(scans), snr_sum)

    chosen = set(by_field[max(by_field, key=field_score)])
    left = set(needed) - covered(chosen)
    while left:
        gains = {}
        for scan in candidates:
            if scan not in chosen:
                gains[scan] = len(candidates[scan][1] & left)
        if not gains or max(gains.values()) == 0:
            break
        scan = max(gains, key=lambda s: (gains[s], candidates[s][2]))
        chosen.add(scan)
        left -= candidates[scan][1]
    return sorted(chosen), left


def check_solutions(bps, names, head, live):
    """Print every (antenna, spw) without a bandpass solution, which loses
    that spw at applycal; ``head`` maps each spw to its subband's GFF spw.
    Returns them as 'ANT:spw' strings."""
    with ms.open_table(bps) as tb:
        ant = tb.getcol('ANTENNA1')
        spw = tb.getcol('SPECTRAL_WINDOW_ID')
        flagged = tb.getcol('FLAG').all(axis=(0, 1))
    have = set()
    for i in range(ant.size):
        if not flagged[i]:
            have.add((int(ant[i]), int(spw[i])))
    missing = []
    for a in range(len(names)):
        for s in range(len(head)):
            if (a, s) in have:
                continue
            missing.append(f'{names[a]}:{s}')
            if (a, head[s]) in live:
                print(f'[bandpass] {names[a]} spw {s}: no bandpass solution, UNEXPECTED')
            else:
                print(f'[bandpass] {names[a]} spw {s}: no bandpass solution (no fringe-fit solution either)')
    return missing


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    # Solve on the flagging step's flags, whatever a later step left behind
    flags.restore_flags(vis, flagging.FLAG_VERSION)
    with ms.open_msmd(vis) as msmd:
        names = msmd.antennanames()
        n_chan = msmd.nchan(0)
        nspw = msmd.nspw()
    scans = ms.scan_info(vis)
    gff = next(c for c in ctx.caltables if c.name == 'gff')

    candidates, live = find_candidates(ctx, ctx.path(gff.table), scans)
    if candidates:
        chosen, uncovered = pick_scans(candidates, live)
        fields = sorted({candidates[s][0] for s in chosen})
    else:
        print('[bandpass] no amplitude-calibrator scan with complete fringe-fit solutions, using the SBD scan')
        chosen = [int(ctx.sbd_scan)]
        fields = [scans[chosen[0]]['field']]
        uncovered = set()
    print(f'[bandpass] scans {chosen} on {", ".join(fields)}')
    for a, h in sorted(uncovered):
        print(f'[bandpass] {names[a]} spw {h}: no candidate scan covers it')

    bps = ctx.path(BPS_FILE)
    ctasks.rmtables(bps)
    ctasks.bandpass(
        vis=vis,
        caltable=bps,
        scan=','.join(str(s) for s in chosen),
        combine='scan' if len(fields) == 1 else 'scan,field',
        solint='inf',
        refant=refant_priority(ctx.refant, names),
        solnorm=True,
        bandtype='B',
        parang=True,
        **ctx.apply_args(include=APPLIED)
    )
    ctx.register(CalTable(BPS_FILE, 'linear,linear', [], 'bps'))
    head = gff.spwmap or list(range(nspw))
    missing = check_solutions(bps, names, head, live)
    ctx.bandpass = {'scans': chosen, 'fields': fields, 'no_solution': missing}

    # Band edges: 2^floor(log2(0.1 n_chan)) channels a side (4 of 64)
    edge = int(2 ** np.floor(np.log2(0.1 * n_chan)))
    ctx.edges_flagged = f'*:0~{edge - 1};{n_chan - edge}~{n_chan - 1}'
    ctasks.flagdata(vis=vis, mode='manual', spw=ctx.edges_flagged, flagbackup=False)
    flags.save_flags(vis, FLAG_VERSION)

    # ACSCL: autocorrelation amplitude after the bandpass, without the amplitude scale
    acscl = ctx.path(ACSCL_FILE)
    ctasks.rmtables(acscl)
    ctasks.accor(vis=vis, caltable=acscl, solint='2min', **ctx.apply_args(include=ACSCL_APPLIED))
    ctasks.smoothcal(vis=vis, tablein=acscl, smoothtime=apriorical.SMOOTH_TIME_S)
    ctx.register(CalTable(ACSCL_FILE, 'nearest', [], 'acscl'))
    ctx.save()

    flags.probe_cal_flags(ctx, 'bandpass')
    plots.make_all(ctx, which=['bps', 'flags_by_stage'])
