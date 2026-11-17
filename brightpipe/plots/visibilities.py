"""Plots read from the calibrated splits: calibrator visibilities against
time, amplitude against uv distance, the field-by-antenna flag matrix, and
the weights against time."""

import os
import numpy as np

from .. import ms
from .style import mpl, hours, gapped, ut_label, ant_color, LOWER, UPPER, FLAGGED


def _split_vis(path):
    """A split MS as per-row arrays: time, antennas, spw, scan, uv distance
    in wavelengths, and the vector average over unflagged channels (NaN if
    none). First polarisation only."""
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


def calibrator_vis(paths, out, title=None, t0=None):
    """Corrected visibilities of one calibrator against time: a row per
    antenna with data, its baselines coloured by the other antenna; amplitude
    and phase per subband. ``paths`` = {subband: split MS}."""
    plt = mpl()
    splits = {}
    for sb, path in paths.items():
        splits[sb] = _split_vis(path)
    names = next(iter(splits.values()))['names']
    if t0 is None:
        t0 = min(float(d['time'].min()) for d in splits.values())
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
                h = hours(d['time'][m], t0)
                ax_amp.plot(h, np.abs(vis), '.', ms=3, color=ant_color(other))
                ax_phase.plot(h, np.degrees(np.angle(vis)), '.', ms=3, color=ant_color(other))
            ax_phase.set_ylim(-180, 180)
            ax_phase.axhline(0, color='#1a1a1a', lw=0.5, alpha=0.5)
            ax_amp.set_ylim(bottom=0)
            if r == 0:
                ax_amp.set_title(f'{sb}: amplitude (Jy)')
                ax_phase.set_title(f'{sb}: phase (deg)')
        axes[r, 0].set_ylabel(names[row])
    for ax in axes[-1]:
        ax.set_xlabel(ut_label(t0))
    handles = []
    for i, name in enumerate(names):
        handles.append(plt.Line2D([], [], marker='o', ls='', color=ant_color(i), label=name))
    fig.legend(handles=handles, ncol=len(names), loc='lower center', fontsize=8, frameon=False, title='other antenna')
    fig.suptitle(title or 'Corrected visibilities', y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.975))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def amp_vs_uvdist(splits, out, title=None):
    """Amplitude against uv distance for the amplitude calibrators, a panel
    per (field, subband) in ``splits`` = [(field, subband, path)]: one point
    per baseline and scan, each baseline labelled once."""
    plt = mpl()
    n = len(splits)
    ncol = min(n, 4)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.9 * nrow + 0.8), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis('off')
    for ax, (field, sb, path) in zip(axes.flat, splits):
        d = _split_vis(path)
        names = d['names']
        color = LOWER if sb == 'lower' else UPPER
        for a, b in sorted(set(zip(d['a1'].tolist(), d['a2'].tolist()))):
            xs, ys = [], []
            for scan in sorted(set(d['scan'].tolist())):
                m = (d['a1'] == a) & (d['a2'] == b) & (d['scan'] == scan) & np.isfinite(d['vis'])
                if m.any():
                    xs.append(d['uvdist'][m].mean() / 1e6)
                    ys.append(np.abs(d['vis'][m].mean()))
            if xs:
                ax.plot(xs, ys, 'o', ms=3, color=color)
                k = int(np.argmax(xs))
                ax.annotate(f'{names[a]}-{names[b]}', (xs[k], ys[k]), xytext=(3, 0),
                            textcoords='offset points', fontsize=5, va='center')
        ax.set_title(f'{field} {sb}', fontsize=9)
        ax.set_xlabel('uv distance (Mλ)')
        ax.set_ylabel('amplitude (Jy)')
        ax.set_ylim(bottom=0)
    fig.suptitle(title or 'Amplitude calibrators: vector-averaged amplitude per baseline and scan', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def field_antenna_matrix(sources, out, title=None):
    """Fields x antennas: flagged fraction of each antenna's baselines in the
    calibrated split, one panel per subband; grey = antenna absent."""
    plt = mpl()
    subbands = sorted({sb for v in sources.values() for sb in v})
    ants = set()
    for v in sources.values():
        for e in v.values():
            ants |= set(e.get('ant_flagged') or {})
    ants = sorted(ants)
    fields = sorted(sources, key=lambda f: (any(e['is_cal'] for e in sources[f].values()), f))
    fig, axes = plt.subplots(1, len(subbands), figsize=(0.75 * len(ants) * len(subbands) + 2.5, 0.22 * len(fields) + 1.8),
                             sharey=True, squeeze=False)
    for ax, sb in zip(axes[0], subbands):
        m = np.full((len(fields), len(ants)), np.nan)
        for i, field in enumerate(fields):
            e = sources[field].get(sb)
            if not e or not e.get('ant_flagged'):
                continue
            for j, a in enumerate(ants):
                if a in e['ant_flagged']:
                    m[i, j] = e['ant_flagged'][a]
        ax.set_facecolor(FLAGGED)
        ax.imshow(m, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(ants)), ants)
        ax.set_title(sb)
        ax.grid(False)
        for i in range(len(fields)):
            for j in range(len(ants)):
                v = m[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f'{v:.2f}'[1:] if v < 1 else '1.0', ha='center', va='center', fontsize=6,
                            color='white' if v > 0.55 else '#1a1a1a')
    axes[0, 0].set_yticks(range(len(fields)), fields, fontsize=7)
    for label, field in zip(axes[0, 0].get_yticklabels(), fields):
        if any(e['is_cal'] for e in sources[field].values()):
            label.set_color('#E69F00')
    fig.suptitle(title or 'Flagged fraction per field and antenna after calibration (orange names: calibrators)', y=0.995)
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
