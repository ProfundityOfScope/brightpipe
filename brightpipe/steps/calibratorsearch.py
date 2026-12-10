"""
Pick the reference antenna and the scan for the instrumental delay, then
solve it. Every interior calibrator scan is fringe-fitted once per candidate
refant; the (scan, refant) with the most antennas detected, then the most
viable solutions, then the highest median SNR wins. config.refant and
config.sbd_scan override either choice.
"""

REQUIRES = ('apriorical',)                                 # steps that must be complete first
CALTABLES = ('sbd',)                                        # registered here; dropped on a rerun from this step
APPLIED = ('accor', 'gcal', 'tsys')                         # tables pre-applied to the solves
SEARCH_REFANTS = ('FD', 'PT', 'KP', 'LA')                   # candidates the search tries
REFANT_ORDER = ('FD', 'PT', 'KP', 'LA', 'OV', 'NL', 'HN')   # fallbacks behind the chosen refant
MINSNR = 10.0                                               # per-scan fits and the delay solve
INTERIOR = (0.2, 0.8)                                       # fraction of the scan range the search covers

import os
import csv
import numpy as np
import casatasks as ctasks

from .. import flags, layout, ms, plots
from ..context import CalTable
from . import flagging

SEARCH_TB = os.path.join(layout.CAL, 'search.sbd')
SBD_FILE = layout.caltable('sbd')
SEARCH_CSV = layout.report('calibratorsearch.csv')
SEARCH_REPORT = layout.report('calibratorsearch_report.txt')


def refant_priority(chosen, present):
    """fringefit refant string: the chosen antenna, then REFANT_ORDER
    restricted to the antennas present"""
    rest = [a for a in REFANT_ORDER if a in present and a != chosen]
    return ','.join([chosen] + rest)


def search_scans(scans, is_calibrator):
    """Calibrator scans in the interior of the run"""
    last = max(scans)
    lo, hi = INTERIOR[0] * last, INTERIOR[1] * last
    return [s for s in sorted(scans) if lo < s < hi and is_calibrator(scans[s]['field'])]


def score(table):
    """(scan, refant) -> antennas detected, viable solutions, median and
    minimum SNR, and the per-(spw, antenna) SNRs, from the search table"""
    with ms.open_table(table) as tb:
        scan = tb.getcol('SCAN_NUMBER')
        ant = tb.getcol('ANTENNA1')
        ref = tb.getcol('ANTENNA2')
        spw = tb.getcol('SPECTRAL_WINDOW_ID')
        snr = tb.getcol('SNR')[0, 0]
    fits = {}
    for i in range(scan.size):
        if ant[i] == ref[i]:
            continue
        fits.setdefault((int(scan[i]), int(ref[i])), []).append((int(spw[i]), int(ant[i]), float(snr[i])))
    scores = {}
    for key, rows in fits.items():
        snrs = [s for _, _, s in rows]
        viable = [(sp, a) for sp, a, s in rows if s > MINSNR]
        scores[key] = {'n_antennas': len({a for _, a in viable}),
                       'n_viable': len(viable),
                       'median_snr': float(np.median(snrs)),
                       'min_snr': float(min(snrs)),
                       'rows': rows}
    return scores


def ranked(scores):
    """(scan, refant) keys, best first"""
    return sorted(scores, key=lambda k: (-scores[k]['n_antennas'], -scores[k]['n_viable'],
                                         -scores[k]['median_snr']))


def write_report(ctx, scores, order, names):
    with open(ctx.path(SEARCH_CSV), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['scan', 'refant', 'spw', 'antenna', 'snr', 'viable'])
        for (scan, ref), s in scores.items():
            for spw, ant, snr in s['rows']:
                w.writerow([scan, names[ref], spw, names[ant], f'{snr:.1f}', int(snr > MINSNR)])
    lines = [f'{"scan":>4} {"refant":6} {"n_ant":>5} {"n_viable":>8} {"median_snr":>10} {"min_snr":>7}']
    for scan, ref in order:
        s = scores[(scan, ref)]
        lines.append(f'{scan:4d} {names[ref]:6} {s["n_antennas"]:5d} {s["n_viable"]:8d} '
                     f'{s["median_snr"]:10.1f} {s["min_snr"]:7.1f}')
    for scan, ref in order[:3]:
        lines.append('')
        lines.append(f'refant={names[ref]} scan={scan}: SNR per spw and antenna')
        by_spw = {}
        for spw, ant, snr in scores[(scan, ref)]['rows']:
            by_spw.setdefault(spw, {})[names[ant]] = snr
        for spw in sorted(by_spw):
            cells = ' '.join(f'{a}={v:.0f}' for a, v in sorted(by_spw[spw].items()))
            lines.append(f'  spw {spw}: {cells}')
    with open(ctx.path(SEARCH_REPORT), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    search_tb = ctx.path(SEARCH_TB)
    sbd_file = ctx.path(SBD_FILE)
    # Solve on the flagging step's flags, whatever a later step left behind
    flags.restore_flags(vis, flagging.FLAG_VERSION)

    with ms.open_msmd(vis) as msmd:
        names = list(msmd.antennanames())
    scans = ms.scan_info(vis)
    refants = [cfg.refant] if cfg.refant else [a for a in SEARCH_REFANTS if a in names]
    cal_scans = [int(cfg.sbd_scan)] if cfg.sbd_scan else search_scans(scans, ctx.is_calibrator)
    for a in refants:
        if a not in names:
            raise ValueError(f'[search] refant {a} is not in this MS ({", ".join(names)})')

    if cfg.refant and cfg.sbd_scan:
        ctx.refant = cfg.refant
        ctx.sbd_scan = str(cfg.sbd_scan)
        ctx.search = {'overridden': True, 'ranked': []}
        print(f'[search] refant={ctx.refant} scan={ctx.sbd_scan} from config')
    else:
        ctasks.rmtables(search_tb)
        failed = 0
        for ant in refants:
            present = [s for s in cal_scans if names.index(ant) in scans[s]['ants']]
            for spw in layout.SUBBANDS.values():
                for scan in present:
                    try:
                        ctasks.fringefit(vis=vis, caltable=search_tb, spw=spw, scan=str(scan),
                                         solint='inf', zerorates=True, refant=ant, minsnr=MINSNR,
                                         globalsolve=False, append=os.path.exists(search_tb),
                                         parang=True, **ctx.apply_args(include=APPLIED))
                    except RuntimeError:          # no fringe on this scan for this refant
                        failed += 1
        if not os.path.exists(search_tb):
            raise RuntimeError('[search] no fringefit solutions at all; check the calibrator scans')
        scores = score(search_tb)
        if not scores:
            raise RuntimeError('[search] search table has no scorable solutions')
        order = ranked(scores)
        write_report(ctx, scores, order, names)
        best_scan, best_ref = order[0]
        ctx.refant = names[best_ref]
        ctx.sbd_scan = str(best_scan)
        top = []
        for scan, ref in order[:5]:
            s = scores[(scan, ref)]
            top.append({'scan': scan, 'refant': names[ref], 'n_antennas': s['n_antennas'],
                        'n_viable': s['n_viable'], 'median_snr': round(s['median_snr'], 1)})
        ctx.search = {'overridden': False, 'ranked': top, 'fits_failed': failed}
        print(f'[search] refant={ctx.refant} scan={ctx.sbd_scan}; {len(scores)} (scan, refant) '
              f'combinations scored, {failed} fits found no fringe')

    ctasks.rmtables(sbd_file)
    for spw in layout.SUBBANDS.values():
        ctasks.fringefit(vis=vis, caltable=sbd_file, spw=spw, scan=ctx.sbd_scan, solint='inf',
                         zerorates=True, refant=ctx.refant, minsnr=MINSNR,
                         append=os.path.exists(sbd_file), globalsolve=True, parang=True,
                         **ctx.apply_args(include=APPLIED))
    ctx.register(CalTable(SBD_FILE, 'nearest', [], 'sbd'))
    ctx.save()
    plots.make_all(ctx, which=['sbd'])
