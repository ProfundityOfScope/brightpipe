"""
A priori calibration: autocorrelation normalisation (accor, smoothed), gain
curves and Tsys from the MS subtables. Also writes
reports/flag_suggestions.txt: the windows where an antenna's Tsys or accor
sits far from the array's, as manual_flags lines ready to paste. Nothing is
flagged here; that decision is the operator's.
"""

REQUIRES = ('fixgains', 'flagging')     # steps that must be complete first
CALTABLES = ('accor', 'gcal', 'tsys')   # registered here; dropped on a rerun from this step
FLAG_STAGES = ('apriori',)              # flag-report stages this step writes
SMOOTH_TIME_S = 1800.0                  # smoothcal window for accor (bandpass uses it for ACSCL)
TSYS_OUTLIER = 5.0                      # suggest flagging Tsys above this times the array median of its spw
ACCOR_RANGE = (0.8, 1.2)                # suggest flagging |accor| outside this
MIN_WINDOW_S = 120.0                    # shorter excursions are not worth a line
MERGE_GAP_S = 600.0                     # windows of one antenna closer than this become one line

import os
import numpy as np
import casatools as ctools
import casatasks as ctasks

from .. import flags, layout, ms, plots
from ..context import CalTable
from . import flagging

ACCOR_FILE = layout.caltable('acc')
GCAL_FILE = layout.caltable('gcal')
TSYS_FILE = layout.caltable('tsys')
SUGGESTIONS = layout.report('flag_suggestions.txt')


def run(ctx):
    vis = ctx.ms
    # Solve on the flagging step's flags, whatever a later step left behind
    flags.restore_flags(vis, flagging.FLAG_VERSION)

    accor = ctx.path(ACCOR_FILE)
    ctasks.rmtables(accor)
    ctasks.accor(vis=vis, caltable=accor, solint='30s')
    ctasks.smoothcal(vis=vis, tablein=accor, smoothtime=SMOOTH_TIME_S)
    ctx.register(CalTable(ACCOR_FILE, 'nearest', [], 'accor'))

    gcal = ctx.path(GCAL_FILE)
    ctasks.rmtables(gcal)
    ctasks.gencal(vis=vis, caltable=gcal, caltype='gc')
    ctx.register(CalTable(GCAL_FILE, 'nearest', [], 'gcal'))

    tsys = ctx.path(TSYS_FILE)
    ctasks.rmtables(tsys)
    ctasks.gencal(vis=vis, caltable=tsys, caltype='tsys', uniform=False)
    ctx.register(CalTable(TSYS_FILE, 'nearest,nearest', [], 'tsys'))

    n = flag_suggestions(ctx)
    print(f'[apriorical] {n} flag suggestion(s) -> {SUGGESTIONS}')
    flags.probe_cal_flags(ctx, 'apriori')
    plots.make_all(ctx, which=['flags_by_stage', 'tsys', 'accor'])


def flag_suggestions(ctx):
    """Write the suggestions file; returns the number of lines"""
    lines = combine(tsys_windows(ctx.path(TSYS_FILE))) + combine(accor_windows(ctx.path(ACCOR_FILE)))
    header = [f'# Windows where an antenna looks bad in the a priori tables of {ctx.session_id}.',
              f'# Tsys above {TSYS_OUTLIER:g}x the array median of its spw, or |accor| outside '
              f'{ACCOR_RANGE[0]}-{ACCOR_RANGE[1]}, for at least {MIN_WINDOW_S:.0f} s.',
              '# Each line is a flagdata list-mode command; copy the ones you agree with into',
              '# config.manual_flags and rerun from flagging. Nothing here has been applied.']
    with open(ctx.path(SUGGESTIONS), 'w', encoding='utf-8') as f:
        f.write('\n'.join(header + lines) + '\n')
    ctx.flag_suggestions = {'file': SUGGESTIONS, 'count': len(lines)}
    return len(lines)


def _solutions(table, column):
    """time, antenna, spw, interval, value (pol 0, chan 0) and antenna names"""
    with ms.open_table(table) as tb:
        d = {'time': tb.getcol('TIME'), 'ant': tb.getcol('ANTENNA1'),
             'spw': tb.getcol('SPECTRAL_WINDOW_ID'), 'interval': tb.getcol('INTERVAL'),
             'value': tb.getcol(column)[0, 0], 'flag': tb.getcol('FLAG')[0, 0]}
    with ms.open_table(os.path.join(table, 'ANTENNA')) as tb:
        d['names'] = list(tb.getcol('NAME'))
    return d


def merge_windows(times, gap):
    """Sorted times -> [(start, end)] split where consecutive times are more
    than ``gap`` apart"""
    windows = []
    for t in sorted(times):
        if windows and t - windows[-1][1] <= gap:
            windows[-1][1] = t
        else:
            windows.append([t, t])
    return windows


def combine(windows):
    """Windows (antenna, spw, start, end, reason) of one kind -> one flagdata
    line per antenna and stretch of time, listing the spws it covers"""
    lines = []
    by_antenna = {}
    for w in windows:
        by_antenna.setdefault(w[0], []).append(w)
    for antenna, mine in sorted(by_antenna.items()):
        mine.sort(key=lambda w: w[2])
        groups = []
        for w in mine:
            if groups and w[2] - groups[-1]['end'] <= MERGE_GAP_S:
                g = groups[-1]
                g['end'] = max(g['end'], w[3])
                g['spws'].add(w[1])
                g['reasons'].append(w[4])
            else:
                groups.append({'start': w[2], 'end': w[3], 'spws': {w[1]}, 'reasons': [w[4]]})
        for g in groups:
            spws = ','.join(str(s) for s in sorted(g['spws']))
            reason = max(g['reasons'])          # the worst excursion names the line
            lines.append(_line(antenna, spws, g['start'], g['end'], reason))
    return lines


def tsys_windows(table):
    d = _solutions(table, 'FPARAM')
    lines = []
    for spw in sorted(set(d['spw'].tolist())):
        in_spw = (d['spw'] == spw) & ~d['flag']
        median = float(np.median(d['value'][in_spw]))
        for ant in sorted(set(d['ant'].tolist())):
            mine = in_spw & (d['ant'] == ant)
            bad = mine & (d['value'] > TSYS_OUTLIER * median)
            if not bad.any():
                continue
            spacing = float(np.median(np.diff(np.sort(d['time'][mine])))) if mine.sum() > 1 else MIN_WINDOW_S
            for start, end in merge_windows(d['time'][bad], 3 * spacing):
                if end - start + spacing < MIN_WINDOW_S:
                    continue
                inside = bad & (d['time'] >= start) & (d['time'] <= end)
                level = float(np.median(d['value'][inside]))
                lines.append((str(d['names'][ant]), int(spw), start - spacing / 2, end + spacing / 2,
                              f'Tsys {level:.0f} K, {level / median:.0f}x the array median'))
    return lines


def accor_windows(table):
    d = _solutions(table, 'CPARAM')
    amp = np.abs(d['value'])
    lines = []
    for spw in sorted(set(d['spw'].tolist())):
        for ant in sorted(set(d['ant'].tolist())):
            mine = (d['spw'] == spw) & (d['ant'] == ant) & ~d['flag']
            bad = mine & ((amp < ACCOR_RANGE[0]) | (amp > ACCOR_RANGE[1]))
            if not bad.any():
                continue
            spacing = float(np.median(np.diff(np.sort(d['time'][mine])))) if mine.sum() > 1 else MIN_WINDOW_S
            for start, end in merge_windows(d['time'][bad], 3 * spacing):
                if end - start + spacing < MIN_WINDOW_S:
                    continue
                inside = bad & (d['time'] >= start) & (d['time'] <= end)
                level = float(np.median(amp[inside]))
                lines.append((str(d['names'][ant]), int(spw), start - spacing / 2, end + spacing / 2,
                              f'accor {level:.2f}'))
    return lines


def _line(antenna, spws, start, end, reason):
    """One flagdata list-mode command; 'X&&*' takes the autocorrelations too"""
    qa = ctools.quanta()
    t0 = qa.time(qa.quantity(float(start), 's'), form='ymd')[0]
    t1 = qa.time(qa.quantity(float(end), 's'), form='ymd')[0]
    return f"mode='manual' antenna='{antenna}&&*' spw='{spws}' timerange='{t0}~{t1}' reason='{reason}'"
