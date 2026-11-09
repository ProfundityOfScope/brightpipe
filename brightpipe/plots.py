"""
Diagnostic plots for a run, one PNG each under work/plots/.

Each function takes paths and writes one figure; ``make_all(ctx)`` makes
whatever the current state allows, so it can become a pipeline step later or
be called from the CASA shell on a half-finished run:

    from brightpipe.context import PipelineContext
    from brightpipe import plots
    plots.make_all(PipelineContext.load())

or ``python -m brightpipe.plots /path/to/session``. Table reads only; the
only writes are the PNGs. matplotlib with the Agg backend; casatools for the
MS and caltables.
"""

from __future__ import annotations

import os
import json
import numpy as np

PLOT_DIR = 'work/plots'   # workdir-relative

# Okabe-Ito: eight colorblind-safe hues, one per spw, assigned in fixed order
SPW_COLORS = ['#0072B2', '#56B4E9', '#009E73', '#CC79A7',
              '#D55E00', '#E69F00', '#F0E442', '#000000']
LOWER, UPPER = '#0072B2', '#D55E00'     # the two subbands when spws are grouped
FLAGGED = '#9e9e9e'


def _mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25,
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def _hours(t, t0):
    return (np.asarray(t, float) - t0) / 3600.0


def _gapped(x, y, max_gap_h=5.0 / 60):
    """Insert NaNs where consecutive x are further apart than max_gap_h, so
    a line is not drawn across times with no solutions."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    o = np.argsort(x); x, y = x[o], y[o]
    gaps = np.where(np.diff(x) > max_gap_h)[0]
    if gaps.size == 0:
        return x, y
    xs, ys = [], []
    last = 0
    for g in gaps:
        xs.extend(x[last:g + 1]); ys.extend(y[last:g + 1]); xs.append(np.nan); ys.append(np.nan)
        last = g + 1
    xs.extend(x[last:]); ys.extend(y[last:])
    return np.array(xs), np.array(ys)


def _ut_label(t0):
    import casatools
    qa = casatools.quanta()
    s = qa.time(qa.quantity(float(t0), 's'), form='ymd')[0]
    return f'hours since {s} UT'


# ----------------------------------------------------------------------
def flag_waterfall(report_path, out, title=None):
    """Stages x antennas heatmap of flagged fraction from flagreport.json,
    plus a total column. Sequential single hue; the number is in every cell."""
    plt = _mpl()
    with open(report_path, encoding='utf-8') as f:
        hist = json.load(f)
    stages = [e['stage'] for e in hist]
    ants = sorted({a for e in hist for a in e.get('antenna', {})})
    cols = ants + ['total']
    m = np.full((len(stages), len(cols)), np.nan)
    for i, e in enumerate(hist):
        for j, a in enumerate(ants):
            m[i, j] = e['antenna'].get(a, np.nan)
        m[i, -1] = e['total']
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2, 0.45 * len(stages) + 1.6))
    im = ax.imshow(m, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(stages)), stages)
    ax.grid(False)
    for i in range(len(stages)):
        for j in range(len(cols)):
            v = m[i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        color='white' if v > 0.55 else '#1a1a1a', fontsize=8)
    ax.axvline(len(ants) - 0.5, color='#1a1a1a', lw=0.8)
    ax.set_title(title or 'Flagged fraction by stage and antenna')
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='flagged fraction')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def flag_occupancy(vis, out, subbands=None, bin_s=30.0, title=None):
    """Per antenna, flagged fraction versus time in ``bin_s`` bins, one line
    per subband (spw group). Scan boundaries as faint vertical lines."""
    plt = _mpl()
    import casatools
    subbands = subbands or {'lower': '0~3', 'upper': '4~7'}
    tb = casatools.table()
    tb.open(os.path.join(vis, 'ANTENNA')); names = list(tb.getcol('NAME')); tb.close()
    tb.open(os.path.join(vis, 'DATA_DESCRIPTION')); dd_spw = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close()
    tb.open(vis)
    try:
        t = tb.getcol('TIME'); a1 = tb.getcol('ANTENNA1'); a2 = tb.getcol('ANTENNA2')
        dd = tb.getcol('DATA_DESC_ID'); scan = tb.getcol('SCAN_NUMBER')
        flag = tb.getcol('FLAG')                      # (npol, nchan, nrow)
    finally:
        tb.close()
    frac = flag.reshape(-1, flag.shape[-1]).mean(axis=0)   # per-row flagged fraction
    spw = dd_spw[dd]
    t0 = float(t.min()); h = _hours(t, t0)
    edges = np.arange(0, h.max() + bin_s / 3600, bin_s / 3600)
    centers = 0.5 * (edges[1:] + edges[:-1])

    def spw_set(sel):
        lo, hi = (int(x) for x in sel.split('~')) if '~' in sel else (int(sel), int(sel))
        return set(range(lo, hi + 1))
    groups = {name: spw_set(sel) for name, sel in subbands.items()}
    colors = [LOWER, UPPER] + SPW_COLORS[2:]

    # scan boundaries
    order = np.argsort(t); sc = scan[order]; hs = h[order]
    starts = hs[np.r_[True, sc[1:] != sc[:-1]]]

    fig, axes = plt.subplots(len(names), 1, figsize=(11, 1.25 * len(names) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (i, name) in zip(axes, enumerate(names)):
        rows = (a1 == i) | (a2 == i)
        for k, (gname, spws) in enumerate(groups.items()):
            m = rows & np.isin(spw, list(spws))
            if not m.any():
                continue
            num, _ = np.histogram(h[m], bins=edges, weights=frac[m])
            den, _ = np.histogram(h[m], bins=edges)
            with np.errstate(invalid='ignore', divide='ignore'):
                y = np.where(den > 0, num / den, np.nan)
            ax.plot(centers, y, color=colors[k], lw=1.6, label=gname)
        for s in starts:
            ax.axvline(s, color='#1a1a1a', lw=0.3, alpha=0.25)
        ax.set_ylim(-0.02, 1.02); ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel(name, rotation=0, ha='right', va='center')
    axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=len(groups), frameon=False)
    axes[-1].set_xlabel(_ut_label(t0))
    fig.suptitle(title or f'Flagged fraction per {bin_s:.0f} s bin, by antenna and subband '
                          f'(vertical lines: scan starts)', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _caltable(path, param):
    import casatools
    tb = casatools.table()
    tb.open(path)
    try:
        d = {'time': tb.getcol('TIME'), 'ant': tb.getcol('ANTENNA1'),
             'spw': tb.getcol('SPECTRAL_WINDOW_ID'), 'flag': tb.getcol('FLAG'),
             'val': tb.getcol(param)}
    finally:
        tb.close()
    tb.open(os.path.join(path, 'ANTENNA')); d['names'] = list(tb.getcol('NAME')); tb.close()
    return d


def tsys_plot(caltable, out, clip=None, title=None):
    """Tsys solutions versus time, one panel per antenna, one color per spw;
    flagged solutions in grey. Log y. Clip limits drawn if given."""
    plt = _mpl()
    d = _caltable(caltable, 'FPARAM')
    val = d['val'][0, 0, :]; flg = d['flag'][0, 0, :]
    t0 = float(d['time'].min()); h = _hours(d['time'], t0)
    ants = sorted(set(d['ant'].tolist()))
    fig, axes = plt.subplots(len(ants), 1, figsize=(11, 1.5 * len(ants) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    good = val[~flg & (val > 0)]
    ymin = max(1.0, 0.7 * np.nanpercentile(good, 1)) if good.size else 1.0
    ymax = max(2 * np.nanpercentile(good, 99.5), 100) if good.size else 1000
    if clip:
        ymax = max(ymax, 1.5 * clip[1])
    for ax, a in zip(axes, ants):
        for s in sorted(set(d['spw'].tolist())):
            m = (d['ant'] == a) & (d['spw'] == s)
            ok = m & ~flg
            ax.plot(h[ok], val[ok], '.', ms=3, color=SPW_COLORS[s % 8], label=f'spw {s}')
            bad = m & flg
            if bad.any():
                ax.plot(h[bad], np.clip(val[bad], ymin, ymax * 0.95), 'x', ms=3, color=FLAGGED, alpha=0.8)
        if clip:
            for c in clip:
                ax.axhline(c, color='#1a1a1a', lw=0.6, ls='--', alpha=0.6)
        ax.set_yscale('log'); ax.set_ylim(ymin, ymax)
        ax.set_ylabel(f'{d["names"][a]}\nTsys (K)')
    axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=8, frameon=False, fontsize=7, markerscale=2)
    axes[-1].set_xlabel(_ut_label(t0))
    fig.suptitle(title or f'Tsys solutions ({os.path.basename(caltable)}); grey x = flagged'
                          + (f', dashed = clip {clip} K' if clip else ''), y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def accor_plot(caltable, out, title=None):
    """Autocorrelation normalization amplitude versus time, one panel per
    antenna, one color per spw; flagged solutions in grey."""
    plt = _mpl()
    d = _caltable(caltable, 'CPARAM')
    amp = np.abs(d['val'][0, 0, :]); flg = d['flag'][0, 0, :]
    t0 = float(d['time'].min()); h = _hours(d['time'], t0)
    ants = sorted(set(d['ant'].tolist()))
    fig, axes = plt.subplots(len(ants), 1, figsize=(11, 1.4 * len(ants) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    good = amp[~flg]
    lo, hi = (np.nanpercentile(good, [0.5, 99.5]) if good.size else (0.5, 1.5))
    pad = 0.15 * max(hi - lo, 0.05)
    for ax, a in zip(axes, ants):
        for s in sorted(set(d['spw'].tolist())):
            m = (d['ant'] == a) & (d['spw'] == s)
            ok = m & ~flg
            ax.plot(*_gapped(h[ok], amp[ok]), '-', lw=1.0, color=SPW_COLORS[s % 8], label=f'spw {s}')
            bad = m & flg
            if bad.any():
                ax.plot(h[bad], np.clip(amp[bad], lo - pad, hi + pad), 'x', ms=3, color=FLAGGED)
        ax.axhline(1.0, color='#1a1a1a', lw=0.5, alpha=0.5)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(f'{d["names"][a]}\n|accor|')
    axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=8, frameon=False, fontsize=7)
    axes[-1].set_xlabel(_ut_label(t0))
    fig.suptitle(title or f'Autocorrelation normalization ({os.path.basename(caltable)}); grey x = flagged', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# fringe-fit tables. FPARAM rows are (phase rad, delay ns, rate s/s,
# dispersive) per polarization; this project records RCP only, so pol 0.
_P_PHASE, _P_DELAY, _P_RATE = 0, 1, 2
_SNR_SENTINEL = 999.0      # fringefit writes this on the reference antenna's own row


def _fringe_table(path):
    import casatools
    tb = casatools.table()
    tb.open(path)
    try:
        fp = tb.getcol('FPARAM')
        d = {'time': tb.getcol('TIME'), 'ant': tb.getcol('ANTENNA1'),
             'ref': tb.getcol('ANTENNA2'), 'spw': tb.getcol('SPECTRAL_WINDOW_ID'),
             'scan': tb.getcol('SCAN_NUMBER'), 'field': tb.getcol('FIELD_ID'),
             'flag': tb.getcol('FLAG')[_P_DELAY, 0, :],
             'snr': tb.getcol('SNR')[_P_PHASE, 0, :].astype(float),
             'phase': fp[_P_PHASE, 0, :].astype(float),
             'delay': fp[_P_DELAY, 0, :].astype(float),
             'rate': fp[_P_RATE, 0, :].astype(float) * 1e12}     # ps/s
    finally:
        tb.close()
    tb.open(os.path.join(path, 'ANTENNA')); d['names'] = list(tb.getcol('NAME')); tb.close()
    tb.open(os.path.join(path, 'FIELD')); d['fields'] = list(tb.getcol('NAME')); tb.close()
    return d


def _rereference(d):
    """Subtract, within each (time, spw) solution interval, the reference
    antenna's own row (ANTENNA1 == ANTENNA2). fringefit leaves a term that
    is common to every antenna in the interval (for the rate, an alias of
    zero at the integration time); it cancels on every baseline, but it hides
    the antenna-relative values a plot should show. Phase is then wrapped to
    degrees in (-180, 180]."""
    groups = {}
    for i, (t, sp) in enumerate(zip(d['time'], d['spw'])):
        groups.setdefault((float(t), int(sp)), []).append(i)
    for rows in groups.values():
        rows = np.array(rows)
        ref = rows[d['ant'][rows] == d['ref'][rows]]
        if ref.size != 1:
            continue
        for key in ('phase', 'delay', 'rate'):
            d[key][rows] = d[key][rows] - d[key][ref[0]]
    d['phase'] = np.degrees((d['phase'] + np.pi) % (2 * np.pi) - np.pi)
    return d


def _scan_info(vis):
    """scan -> {'field': name, 'ants': [antenna ids]} from the MS"""
    import casatools
    msmd = casatools.msmetadata()
    msmd.open(vis)
    try:
        return {int(s): {'field': msmd.namesforfields(msmd.fieldsforscan(s))[0],
                         'ants': [int(a) for a in msmd.antennasforscan(s)]}
                for s in msmd.scannumbers()}
    finally:
        msmd.close()


def sbd_plot(caltable, out, minsnr=None, title=None):
    """Instrumental (single-band) delay of each antenna relative to the
    reference antenna, per spw, with the solution SNR below. One scan, so
    the x axis is the spw; lines are broken between subbands."""
    plt = _mpl()
    d = _rereference(_fringe_table(caltable))
    names = d['names']
    ants = sorted(set(d['ant'].tolist())); spws = sorted(set(d['spw'].tolist()))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    for k, a in enumerate(ants):
        color = SPW_COLORS[k % 8]
        ok = (d['ant'] == a) & ~d['flag']
        o = np.argsort(d['spw'][ok])
        x = d['spw'][ok][o].astype(float); y = d['delay'][ok][o]; snr = d['snr'][ok][o]
        if x.size:
            ax1.plot(*_gapped(x, y, 1.5), 'o-', ms=4, lw=1.1, color=color)
            ax1.annotate(names[a], (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points',
                         va='center', fontsize=8, color=color)
            real = snr != _SNR_SENTINEL
            ax2.plot(*_gapped(x[real], snr[real], 1.5), 'o-', ms=4, lw=1.1, color=color)
        bad = (d['ant'] == a) & d['flag']
        if bad.any():
            ax1.plot(d['spw'][bad], np.zeros(bad.sum()), 'x', ms=6, color=FLAGGED)
            ax2.plot(d['spw'][bad], np.full(bad.sum(), minsnr or 1.0), 'x', ms=6, color=FLAGGED)
    ax1.axhline(0, color='#1a1a1a', lw=0.5, alpha=0.5)
    ax1.set_ylabel('delay relative to refant (ns)')
    ax2.set_yscale('log'); ax2.set_ylabel('SNR')
    if minsnr:
        ax2.axhline(minsnr, color='#1a1a1a', lw=0.6, ls='--', alpha=0.6)
    ax2.set_xticks(spws, [f'spw {s}' for s in spws])
    scan = sorted(set(d['scan'].tolist()))
    fld = sorted({d['fields'][i] for i in d['field']})
    ref = sorted({names[r] for r in d['ref'] if r >= 0})
    fig.suptitle(title or f'Single-band delays ({os.path.basename(caltable)}): scan {",".join(map(str, scan))} '
                          f'on {",".join(fld)}, refant {",".join(ref)}; grey x = no solution', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fringe_plot(caltable, out, minsnr=None, title=None):
    """Fringe-fit solutions versus time, one row per antenna: phase, delay
    and rate relative to the reference antenna, and SNR. One color per spw;
    failed solutions as grey x along the bottom of the SNR panel."""
    plt = _mpl()
    d = _rereference(_fringe_table(caltable))
    names = d['names']
    t0 = float(d['time'].min()); h = _hours(d['time'], t0)
    ants = sorted(set(d['ant'].tolist())); spws = sorted(set(d['spw'].tolist()))
    cols = [('phase', 'phase rel. to refant (deg)'), ('delay', 'delay rel. to refant (ns)'),
            ('rate', 'rate rel. to refant (ps/s)'), ('snr', 'SNR')]
    ok_all = ~d['flag']
    own = d['ant'] == d['ref']            # the refant's own rows: zeros and a sentinel SNR
    lim = {'phase': (-190, 190)}
    for key in ('delay', 'rate'):
        v = d[key][ok_all & ~own]
        lo, hi = (np.nanpercentile(v, [1, 99]) if v.size else (-1, 1))
        pad = 0.15 * max(hi - lo, 1e-3)
        lim[key] = (min(lo, 0) - pad, max(hi, 0) + pad)
    s = d['snr'][ok_all & ~own & np.isfinite(d['snr'])]
    floor = 0.4 * minsnr if minsnr else 1.0
    lim['snr'] = (floor, 3 * np.nanpercentile(s, 99.5) if s.size else 1e3)

    fig, axes = plt.subplots(len(ants), 4, figsize=(15, 1.45 * len(ants) + 1.4), sharex=True)
    axes = np.atleast_2d(axes)
    for r, a in enumerate(ants):
        for c, (key, label) in enumerate(cols):
            ax = axes[r, c]
            for sp in spws:
                m = (d['ant'] == a) & (d['spw'] == sp) & ~d['flag']
                if key == 'snr':
                    m &= ~own
                ax.plot(h[m], d[key][m], '.', ms=3.5, color=SPW_COLORS[sp % 8],
                        label=f'spw {sp}' if (r == 0 and c == 0) else None)
            if key == 'snr':
                ax.set_yscale('log')
                bad = (d['ant'] == a) & d['flag']
                if bad.any():
                    ax.plot(h[bad], np.full(bad.sum(), floor * 1.2), 'x', ms=3, color=FLAGGED)
                if minsnr:
                    ax.axhline(minsnr, color='#1a1a1a', lw=0.6, ls='--', alpha=0.6)
            else:
                ax.axhline(0, color='#1a1a1a', lw=0.4, alpha=0.4)
            ax.set_ylim(lim[key])
            if c == 0:
                ax.set_ylabel(names[a], rotation=0, ha='right', va='center', fontsize=10)
            if r == 0:
                ax.set_title(label, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(_ut_label(t0))
    fig.legend(loc='upper center', ncol=len(spws), frameon=False, fontsize=7, markerscale=2.5,
               bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(title or f'Fringe-fit solutions ({os.path.basename(caltable)}); grey x = no solution'
                          + (f', dashed = minsnr {minsnr:g}' if minsnr else ''), y=0.995, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def fringe_matrix(caltable, out, scans=None, title=None):
    """Antennas x scans: how many spws got a solution. ``scans`` (scan ->
    {'field', 'ants'}) marks antennas that were not in a scan; without it
    every antenna is assumed present in every scan."""
    plt = _mpl()
    d = _fringe_table(caltable)
    names = d['names']
    nspw = len(set(d['spw'].tolist()))
    scan_list = sorted(set(d['scan'].tolist()))
    m = np.full((len(names), len(scan_list)), np.nan)
    labels = []
    for j, sc in enumerate(scan_list):
        rows = d['scan'] == sc
        labels.append(f'{sc} {d["fields"][d["field"][rows][0]]}')
        present = scans[int(sc)]['ants'] if scans and int(sc) in scans else range(len(names))
        for a in present:
            sel = rows & (d['ant'] == a)
            m[a, j] = (~d['flag'][sel]).sum() if sel.any() else 0
    fig, ax = plt.subplots(figsize=(0.22 * len(scan_list) + 2.5, 0.42 * len(names) + 2.4))
    ax.set_facecolor('#e6e6e6')
    im = ax.imshow(m, cmap='Blues', vmin=0, vmax=nspw, aspect='auto')
    ax.set_xticks(range(len(scan_list)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(scan_list)):
            v = m[i, j]
            if np.isfinite(v) and v < nspw:
                ax.text(j, i, f'{int(v)}', ha='center', va='center', fontsize=7,
                        color='white' if v > 0.6 * nspw else '#1a1a1a')
    ax.set_title(title or f'Fringe-fit solutions per scan ({os.path.basename(caltable)}): '
                          f'spws solved out of {nspw}; grey = antenna not in scan', fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label='spws with a solution')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def flags_by_scan(report_path, out, after=None, before=None, scans=None, roles=None, title=None):
    """Flagged fraction per scan from two stages of the flag report: bars for
    ``after`` (default: the last stage with per-scan data), black ticks for
    ``before`` (default: the stage before it). With ``roles`` (scan ->
    'science'/'calibrator') science and calibrator scans get different hues
    and science scans are labelled with their field."""
    plt = _mpl()
    with open(report_path, encoding='utf-8') as f:
        hist = [e for e in json.load(f) if e.get('scan')]
    if not hist:
        return None
    by = {e['stage']: e for e in hist}
    e_after = by[after] if after in by else hist[-1]
    if before in by:
        e_before = by[before]
    else:
        idx = hist.index(e_after)
        e_before = hist[idx - 1] if idx > 0 else None
    scan_ids = sorted(e_after['scan'], key=int)
    x = np.arange(len(scan_ids))
    y = np.array([e_after['scan'][s] for s in scan_ids])
    role = [(roles or {}).get(int(s), 'science') for s in scan_ids]
    colors = [LOWER if r == 'science' else '#E69F00' for r in role]
    fig, ax = plt.subplots(figsize=(0.17 * len(scan_ids) + 2.5, 4.2))
    ax.bar(x, y, color=colors, width=0.8)
    if e_before is not None:
        yb = np.array([e_before['scan'].get(s, np.nan) for s in scan_ids])
        ax.plot(x, yb, '_', ms=7, mew=1.5, color='#1a1a1a', label=f'after {e_before["stage"]}')
    if scans:
        for xi, s, r in zip(x, scan_ids, role):
            if r == 'science' and int(s) in scans:
                ax.text(xi, min(y[xi] + 0.02, 0.9), scans[int(s)]['field'], rotation=90,
                        ha='center', va='bottom', fontsize=6)
    ax.set_ylim(0, 1.02); ax.set_xlim(-0.8, len(scan_ids) - 0.2)
    ax.set_xticks(x, scan_ids, rotation=90, fontsize=6)
    ax.set_xlabel('scan'); ax.set_ylabel('flagged fraction')
    from matplotlib.patches import Patch
    handles = [Patch(color=LOWER, label=f'science scan, after {e_after["stage"]}'),
               Patch(color='#E69F00', label=f'calibrator scan, after {e_after["stage"]}')]
    handles += ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc='upper left', ncol=3, frameon=False, fontsize=8,
              bbox_to_anchor=(0, 1.12))
    ax.set_title(title or 'Flagged fraction by scan', y=1.14, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
def make_all(ctx, which=None, flag_stage=None, flag_before='apriori'):
    """Make every plot the current state allows (or only ``which``). Returns
    the list of files written. Safe on a half-finished run. ``flag_stage``
    is the flag-report stage the by-scan plot shows against ``flag_before``
    (default: the last stage with per-scan data)."""
    os.makedirs(ctx.path(PLOT_DIR), exist_ok=True)
    cfg = ctx.config
    made = []

    def want(name):
        return which is None or name in which

    rep = ctx.path('work/support/flagreport.json')
    if want('flags_by_stage') and os.path.exists(rep):
        made.append(flag_waterfall(rep, ctx.path(PLOT_DIR, 'flags_by_stage.png'),
                                   title=f'{getattr(ctx, "session_id", "")}: flagged fraction by stage'))
    if want('flags_vs_time') and getattr(ctx, 'session_ms', None) and os.path.exists(ctx.ms):
        made.append(flag_occupancy(ctx.ms, ctx.path(PLOT_DIR, 'flags_vs_time.png'),
                                   subbands=cfg.subbands))
    tables = {c.name: ctx.path(c.table) for c in ctx.caltables}
    if want('tsys') and 'tsys' in tables and os.path.exists(tables['tsys']):
        made.append(tsys_plot(tables['tsys'], ctx.path(PLOT_DIR, 'tsys.png'), clip=cfg.tsys_clip))
    if want('accor') and 'accor' in tables and os.path.exists(tables['accor']):
        made.append(accor_plot(tables['accor'], ctx.path(PLOT_DIR, 'accor.png')))
    if want('sbd') and 'sbd' in tables and os.path.exists(tables['sbd']):
        made.append(sbd_plot(tables['sbd'], ctx.path(PLOT_DIR, 'sbd.png'), minsnr=cfg.search_minsnr))
    have_ms = getattr(ctx, 'session_ms', None) and os.path.exists(ctx.ms)
    scans = _scan_info(ctx.ms) if have_ms and (want('gff_matrix') or want('flags_by_scan')) else None
    if want('gff') and 'gff' in tables and os.path.exists(tables['gff']):
        made.append(fringe_plot(tables['gff'], ctx.path(PLOT_DIR, 'gff.png'), minsnr=cfg.gff_minsnr))
    if want('gff_matrix') and 'gff' in tables and os.path.exists(tables['gff']):
        made.append(fringe_matrix(tables['gff'], ctx.path(PLOT_DIR, 'gff_matrix.png'), scans=scans))
    if want('flags_by_scan') and os.path.exists(rep) and scans:
        roles = {s: 'science' if ctx.is_science(v['field']) else 'calibrator' for s, v in scans.items()}
        f = flags_by_scan(rep, ctx.path(PLOT_DIR, 'flags_by_scan.png'), after=flag_stage,
                          before=flag_before, scans=scans, roles=roles,
                          title=f'{getattr(ctx, "session_id", "")}: flagged fraction by scan')
        if f:
            made.append(f)
    for m in made:
        print(f'[plots] {os.path.relpath(m, ctx.workdir)}')
    return made


ALL_PLOTS = ('flags_by_stage', 'flags_vs_time', 'tsys', 'accor', 'sbd', 'gff', 'gff_matrix', 'flags_by_scan')


if __name__ == '__main__':
    # python -m brightpipe.plots [session_dir] [plot names...]
    import sys
    from .context import PipelineContext
    dirs = [a for a in sys.argv[1:] if os.path.isdir(a)]
    names = [a for a in sys.argv[1:] if a in ALL_PLOTS]
    make_all(PipelineContext.load(dirs[-1] if dirs else None), which=names or None)
