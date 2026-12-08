"""Plots read from the calibrated splits: calibrator visibilities against
time, amplitude against uv distance, the field-by-antenna flag matrix, and
the weights against time."""

import os
import re
import numpy as np

from .. import ms
from .style import mpl, hours, gapped, ut_label, ant_color, LOWER, UPPER, FLAGGED


def _split_vis(path):
    """A split MS as per-row arrays: time, antennas, spw, scan, uv distance
    in wavelengths, and the vector average over unflagged channels (NaN if
    none). First polarization only."""
    import casatools
    tb = casatools.table()
    tb.open(path)
    try:
        d = {'time': tb.getcol('TIME'), 'a1': tb.getcol('ANTENNA1'), 'a2': tb.getcol('ANTENNA2'),
             'scan': tb.getcol('SCAN_NUMBER')}
        dd = tb.getcol('DATA_DESC_ID')
        uvw = tb.getcol('UVW')
        data = tb.getcol('DATA')[0]
        flag = tb.getcol('FLAG')[0]
    finally:
        tb.close()
    tb.open(os.path.join(path, 'ANTENNA')); d['names'] = list(tb.getcol('NAME')); tb.close()
    tb.open(os.path.join(path, 'DATA_DESCRIPTION')); dd_spw = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close()
    tb.open(os.path.join(path, 'SPECTRAL_WINDOW')); freq = tb.getcol('CHAN_FREQ').mean(axis=0); tb.close()
    d['spw'] = dd_spw[dd]
    count = (~flag).sum(axis=0)
    total = np.where(flag, 0, data).sum(axis=0)
    vis = np.full(count.shape, np.nan + 0j)
    vis[count > 0] = total[count > 0] / count[count > 0]
    d['vis'] = vis
    d['uvdist'] = np.hypot(uvw[0], uvw[1]) * freq[d['spw']] / 2.99792458e8
    return d


def scan_axis(splits):
    """A time axis with the gaps between scans taken out: every scan gets a
    slot one unit wide and time runs left to right inside it. Returns
    ({scan: (slot, start, end)}, tick positions, tick labels); the labels
    are the scan number over its UT start."""
    spans = {}
    for d in splits.values():
        for scan in sorted(set(d['scan'].tolist())):
            t = d['time'][d['scan'] == scan]
            lo, hi = float(t.min()), float(t.max())
            if scan in spans:
                lo, hi = min(lo, spans[scan][0]), max(hi, spans[scan][1])
            spans[scan] = (lo, hi)
    slots = {}
    ticks, labels = [], []
    for k, scan in enumerate(sorted(spans)):
        lo, hi = spans[scan]
        slots[scan] = (k, lo, hi)
        ticks.append(k + 0.5)
        minutes = int(lo % 86400) // 60          # MS times are UTC seconds
        labels.append(f'{scan}\n{minutes // 60:02d}:{minutes % 60:02d}')
    return slots, ticks, labels


def on_scan_axis(time, scan, slots):
    """Positions on the scan axis: 0.1 to 0.9 of each scan's slot"""
    x = np.empty(time.size)
    for s in set(scan.tolist()):
        k, lo, hi = slots[s]
        m = scan == s
        x[m] = k + 0.1 + 0.8 * (time[m] - lo) / max(hi - lo, 1.0)
    return x


def calibrator_vis(paths, out, title=None):
    """Corrected visibilities of one calibrator, scan by scan: a row per
    antenna with data, its baselines colored by the other antenna; amplitude
    and phase per subband. The x axis is the scans side by side with the
    time between them left out, so they can be compared. ``paths`` =
    {subband: split MS}."""
    plt = mpl()
    splits = {}
    for sb, path in paths.items():
        splits[sb] = _split_vis(path)
    names = next(iter(splits.values()))['names']
    slots, ticks, labels = scan_axis(splits)
    present = []
    for i in range(len(names)):
        for d in splits.values():
            mine = ((d['a1'] == i) | (d['a2'] == i)) & np.isfinite(d['vis'])
            if mine.any() and i not in present:
                present.append(i)
    n_ant = len(present)
    fig, axes = plt.subplots(n_ant, 2 * len(splits), figsize=(6.4 * len(splits), 1.4 * n_ant + 1.6),
                             sharex=True, squeeze=False)
    for r, row in enumerate(present):
        for k, (sb, d) in enumerate(splits.items()):
            ax_amp, ax_phase = axes[r, 2 * k], axes[r, 2 * k + 1]
            for other in range(len(names)):
                if other == row:
                    continue
                m = ((d['a1'] == row) & (d['a2'] == other)) | ((d['a1'] == other) & (d['a2'] == row))
                m &= np.isfinite(d['vis'])
                if not m.any():
                    continue
                vis = d['vis'][m].copy()
                vis[d['a2'][m] == row] = np.conj(vis[d['a2'][m] == row])   # phase as seen from this antenna
                x = on_scan_axis(d['time'][m], d['scan'][m], slots)
                ax_amp.plot(x, np.abs(vis), '.', ms=3, color=ant_color(other))
                ax_phase.plot(x, np.degrees(np.angle(vis)), '.', ms=3, color=ant_color(other))
            ax_phase.set_ylim(-180, 180)
            ax_phase.axhline(0, color='#1a1a1a', lw=0.5, alpha=0.5)
            ax_amp.set_ylim(bottom=0)
            for ax in (ax_amp, ax_phase):
                ax.set_xlim(0, len(slots))
                ax.set_xticks(ticks, labels, fontsize=7)
                ax.grid(False, axis='x')
                for k in range(1, len(slots)):
                    ax.axvline(k, color='#1a1a1a', lw=0.4, alpha=0.3)
            if r == 0:
                ax_amp.set_title(f'{sb}: amplitude (Jy)')
                ax_phase.set_title(f'{sb}: phase (deg)')
        axes[r, 0].set_ylabel(names[row])
    fig.supxlabel('scan and its UT start; the time between scans is left out', fontsize=9, y=0.065)
    handles = []
    for i, name in enumerate(names):
        handles.append(plt.Line2D([], [], marker='o', ls='', color=ant_color(i), label=name))
    fig.legend(handles=handles, ncol=len(names), loc='lower center', fontsize=8, frameon=False, title='other antenna')
    fig.suptitle(title or 'Corrected visibilities', y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.975))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def amp_vs_uvdist(splits, out, title=None):
    """Amplitude against uv distance for the amplitude calibrators, a panel
    per field with its subbands in their colors on one pair of axes;
    ``splits`` = [(field, subband, path)]. One point per baseline and scan;
    each baseline is named once, at its longest spacing."""
    plt = mpl()
    by_field = {}
    for field, sb, path in splits:
        by_field.setdefault(field, []).append((sb, path))
    n = len(by_field)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow + 1.0), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis('off')
    colors = {'lower': LOWER, 'upper': UPPER}
    seen = []
    for ax, field in zip(axes.flat, by_field):
        longest = {}       # baseline -> its point farthest out, over the subbands
        for sb, path in by_field[field]:
            if sb not in seen:
                seen.append(sb)
            d = _split_vis(path)
            names = d['names']
            for a, b in sorted(set(zip(d['a1'].tolist(), d['a2'].tolist()))):
                xs, ys = [], []
                for scan in sorted(set(d['scan'].tolist())):
                    m = (d['a1'] == a) & (d['a2'] == b) & (d['scan'] == scan) & np.isfinite(d['vis'])
                    if m.any():
                        xs.append(d['uvdist'][m].mean() / 1e6)
                        ys.append(np.abs(d['vis'][m].mean()))
                if not xs:
                    continue
                ax.plot(xs, ys, 'o', ms=3, color=colors.get(sb, '#444444'))
                k = int(np.argmax(xs))
                name = f'{names[a]}-{names[b]}'
                if name not in longest or xs[k] > longest[name][0]:
                    longest[name] = (xs[k], ys[k])
        for name, (x, y) in longest.items():
            ax.annotate(name, (x, y), xytext=(3, 0), textcoords='offset points', fontsize=5, va='center')
        ax.set_title(field, fontsize=9)
        ax.set_xlabel('uv distance (Mλ)')
        ax.set_ylabel('amplitude (Jy)')
        ax.set_ylim(bottom=0)
    handles = []
    for sb in seen:
        handles.append(plt.Line2D([], [], marker='o', ls='', color=colors.get(sb, '#444444'), label=sb))
    fig.legend(handles=handles, ncol=len(handles), loc='lower center', fontsize=8, frameon=False)
    fig.suptitle(title or 'Amplitude calibrators: vector-averaged amplitude per baseline and scan', y=0.995)
    fig.tight_layout(rect=(0, 0.6 / (3.0 * nrow + 1.0), 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


SPREAD_MARK = 0.05      # a cell is marked when its phase centers differ by more than this


def pointing_rows(sources):
    """(label, fields, is_cal) per row of the matrix: the phase centers of
    one pointing (P<nnn>P<mm> names sharing P<nnn>) share a row, every other
    field has its own. Science rows first."""
    groups = {}
    for field in sorted(sources):
        m = re.match(r'(P\d+)P\d+$', field)
        key = m.group(1) if m else field
        groups.setdefault(key, []).append(field)
    rows = []
    for key, fields in groups.items():
        is_cal = False
        for f in fields:
            for e in sources[f].values():
                if e['is_cal']:
                    is_cal = True
        label = fields[0] if len(fields) == 1 else f'{key} ({len(fields)} centers)'
        rows.append((label, fields, is_cal))
    rows.sort(key=lambda r: (r[2], r[0]))
    return rows


def field_antenna_matrix(sources, out, title=None):
    """Pointings x antennas: flagged fraction of each antenna's baselines in
    the calibrated splits, one panel per subband; gray = antenna absent. A
    pointing with several phase centers shows their mean, with a dot where
    the centers differ by more than SPREAD_MARK."""
    plt = mpl()
    subbands = sorted({sb for v in sources.values() for sb in v})
    ants = set()
    for v in sources.values():
        for e in v.values():
            ants |= set(e.get('ant_flagged') or {})
    ants = sorted(ants)
    rows = pointing_rows(sources)
    fig, axes = plt.subplots(1, len(subbands), figsize=(0.75 * len(ants) * len(subbands) + 2.5, 0.22 * len(rows) + 1.8),
                             sharey=True, squeeze=False)
    for ax, sb in zip(axes[0], subbands):
        m = np.full((len(rows), len(ants)), np.nan)
        spread = np.zeros((len(rows), len(ants)))
        for i, (label, fields, is_cal) in enumerate(rows):
            for j, a in enumerate(ants):
                values = []
                for field in fields:
                    e = sources[field].get(sb)
                    if e and e.get('ant_flagged') and a in e['ant_flagged']:
                        values.append(e['ant_flagged'][a])
                if values:
                    m[i, j] = np.mean(values)
                    spread[i, j] = max(values) - min(values)
        ax.set_facecolor(FLAGGED)
        ax.imshow(m, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(ants)), ants)
        ax.set_title(sb)
        ax.grid(False)
        for i in range(len(rows)):
            for j in range(len(ants)):
                v = m[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(j, i, f'{v:.2f}'[1:] if v < 0.995 else '1.0', ha='center', va='center', fontsize=6,
                        color='white' if v > 0.55 else '#1a1a1a')
                if spread[i, j] > SPREAD_MARK:
                    ax.plot(j + 0.36, i - 0.22, 'o', ms=3, color=UPPER, mec='white', mew=0.4)
    axes[0, 0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
    for label, row in zip(axes[0, 0].get_yticklabels(), rows):
        if row[2]:
            label.set_color('#E69F00')
    fig.suptitle(title or 'Flagged fraction per pointing and antenna after calibration', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def weights_vs_time(vis, out, subbands=None, title=None, t0=None):
    """Median weight of each antenna's unflagged cross-correlations per scan,
    against time, a panel per subband. After applycal with calwt these carry
    Tsys and the gain curve."""
    plt = mpl()
    import casatools
    subbands = subbands or {'lower': '0~3', 'upper': '4~7'}
    tb = casatools.table()
    tb.open(os.path.join(vis, 'ANTENNA')); names = list(tb.getcol('NAME')); tb.close()
    tb.open(os.path.join(vis, 'DATA_DESCRIPTION')); dd_spw = tb.getcol('SPECTRAL_WINDOW_ID'); tb.close()
    tb.open(vis)
    try:
        t = tb.getcol('TIME'); a1 = tb.getcol('ANTENNA1'); a2 = tb.getcol('ANTENNA2')
        dd = tb.getcol('DATA_DESC_ID'); scan = tb.getcol('SCAN_NUMBER')
        weight = tb.getcol('WEIGHT')[0]
        flagged = tb.getcol('FLAG').all(axis=(0, 1))
    finally:
        tb.close()
    spw = dd_spw[dd]
    t0 = float(t.min()) if t0 is None else float(t0)
    usable = (a1 != a2) & ~flagged
    scans = sorted(set(scan.tolist()))
    fig, axes = plt.subplots(len(subbands), 1, figsize=(10, 2.6 * len(subbands) + 1), sharex=True, squeeze=False)
    for ax, (sb, sel) in zip(axes[:, 0], subbands.items()):
        in_sb = usable & np.isin(spw, ms.spw_ids(sel))
        for i, name in enumerate(names):
            mine = in_sb & ((a1 == i) | (a2 == i))
            x, y = [], []
            for s in scans:
                m = mine & (scan == s)
                if m.any():
                    x.append(float(hours(t[m].mean(), t0)))
                    y.append(float(np.median(weight[m])))
            if x:
                ax.plot(*gapped(x, y, 0.5), '.-', ms=4, lw=0.9, color=ant_color(i))
                ax.annotate(name, (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points',
                            va='center', fontsize=8, color=ant_color(i))
        ax.set_yscale('log')
        ax.set_ylabel(f'{sb}: median weight')
    axes[-1, 0].set_xlabel(ut_label(t0))
    fig.suptitle(title or 'Visibility weights per antenna and scan after applycal', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
