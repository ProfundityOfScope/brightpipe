"""
The session on the sky: the science targets and the calibrators they take
their fringe-fit solutions from, coloured by flagged fraction, with the
Galactic plane drawn in.
"""

import numpy as np

from .. import schedule
from .style import mpl

# rows: the Galactic x, y and z axes in ICRS
GALACTIC = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                     [0.4941094279, -0.4448296300, 0.7469822445],
                     [-0.8676661490, -0.1980763734, 0.4559837762]])
MARKERS = {'science': 'o', 'phase_cal': 'D', 'amp_cal': '^'}
ROLE_LABELS = {'science': 'science target', 'phase_cal': 'phase calibrator',
               'amp_cal': 'amplitude calibrator'}
RING = '#D55E00'
PLANE = '#E69F00'
MARK_PT = 4.5          # mark radius, points
RING_PT = 8.0          # ring radius, points
FONT_PT = 7.0
PAD_DEG = 2.5          # sky kept clear around the outermost fields


def nearest_calibrators(scans, times, roles):
    """science field -> the calibrators whose scans are nearest in time to
    the start or the end of one of its scans: the ones whose fringe-fit
    solutions bracket it. ``times`` is scan -> (start, end)."""
    cal = []
    for s in sorted(scans):
        if roles.get(scans[s]['field']) in schedule.CAL_ROLES:
            cal.append((0.5 * (times[s][0] + times[s][1]), scans[s]['field']))
    pairs = {}
    if not cal:
        return pairs
    for s in sorted(scans):
        field = scans[s]['field']
        if roles.get(field) != schedule.SCIENCE:
            continue
        names = pairs.setdefault(field, [])
        for t in times[s]:
            gap, name = min((abs(c[0] - t), c[1]) for c in cal)
            if name not in names:
                names.append(name)
    return pairs


def unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def galactic_to_icrs(l, b):
    """ICRS ra, dec in degrees of Galactic l, b in degrees"""
    v = GALACTIC.T @ unit(l, b)
    return np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))


def project(ra, dec, ra0, dec0):
    """Stereographic about (ra0, dec0): x east and y north in degrees at the
    centre; NaN on the far side of the sky"""
    d, a = np.radians(dec), np.radians(np.asarray(ra, float) - ra0)
    s0, c0 = np.sin(np.radians(dec0)), np.cos(np.radians(dec0))
    cosc = s0 * np.sin(d) + c0 * np.cos(d) * np.cos(a)
    k = np.where(cosc > -0.5, 2 / (1 + np.maximum(cosc, -0.5)), np.nan)
    x = k * np.cos(d) * np.sin(a)
    y = k * (c0 * np.sin(d) - s0 * np.cos(d) * np.cos(a))
    return np.degrees(x), np.degrees(y)


def spread(xy, radii):
    """Push apart marks closer than their radii allow, in place. Returns how
    many moved."""
    moved = set()
    for sweep in range(40):
        for i in range(len(xy)):
            for j in range(i + 1, len(xy)):
                need = radii[i] + radii[j] - 1.5
                dx, dy = xy[j][0] - xy[i][0], xy[j][1] - xy[i][1]
                dist = np.hypot(dx, dy)
                if dist >= need:
                    continue
                if dist < 0.5:
                    dx, dy = 1.0, 0.35
                    dist = np.hypot(dx, dy)
                push = (need - dist) / 2 + 0.01
                xy[i][0] -= dx / dist * push
                xy[i][1] -= dy / dist * push
                xy[j][0] += dx / dist * push
                xy[j][1] += dy / dist * push
                moved.add(i)
                moved.add(j)
    return len(moved)


def overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def place_label(x, y, gap0, text, taken, frame):
    """A free spot for ``text`` beside the mark at (x, y), points: the lower
    left corner of the label and whether it sits away from its mark. Boxes are
    (x0, y0, x1, y1); the chosen one is added to ``taken``."""
    w, h = 0.6 * FONT_PT * len(text), 1.25 * FONT_PT
    steps = (0, 8, 18, 30, 44, 60)
    for k in range(len(steps)):
        gap = gap0 + steps[k]
        d = 0.75 * gap
        spots = [(x + gap, y - h / 2), (x - gap - w, y - h / 2), (x - w / 2, y + gap), (x - w / 2, y - gap - h),
                 (x + d, y + d), (x + d, y - d - h), (x - d - w, y + d), (x - d - w, y - d - h)]
        for sx, sy in spots:
            box = (sx - 1, sy - 1, sx + w + 1, sy + h + 1)
            if box[0] < frame[0] or box[1] < frame[1] or box[2] > frame[2] or box[3] > frame[3]:
                continue
            if any(overlaps(box, other) for other in taken):
                continue
            taken.append(box)
            return sx, sy, k > 0
    return None


def ra_label(ra):
    minutes = int(round((ra % 360) * 4))
    if minutes % 60:
        return f'{minutes // 60}h{minutes % 60:02d}m'
    return f'{minutes // 60}h'


def crossing(x, y, axis, value):
    """Where the line (x, y) first crosses ``value`` on axis 0 (x) or 1 (y):
    its coordinate on the other axis, or None"""
    along, other = (x, y) if axis == 0 else (y, x)
    for i in range(1, len(along)):
        a, b = along[i - 1], along[i]
        if np.isfinite(a) and np.isfinite(b) and a != b and (a - value) * (b - value) <= 0:
            return other[i - 1] + (other[i] - other[i - 1]) * (value - a) / (b - a)
    return None


def sky_map(fields, pairs, out, title=None):
    """``fields``: dicts with name, role, ra, dec (ICRS degrees), flagged
    (mean of the subbands), dropped (subbands not imaged) and n_sub. Only
    science fields and the calibrators in ``pairs`` are drawn. A dotted ring
    marks a field with some subbands dropped, a solid ring one with all."""
    plt = mpl()
    from matplotlib.lines import Line2D
    paired = set()
    for names in pairs.values():
        paired |= set(names)
    shown = [f for f in fields if f['role'] == 'science' or f['name'] in paired]
    if not shown:
        return None

    centre = np.sum([unit(f['ra'], f['dec']) for f in shown], axis=0)
    ra0 = np.degrees(np.arctan2(centre[1], centre[0])) % 360
    dec0 = np.degrees(np.arctan2(centre[2], np.hypot(centre[0], centre[1])))
    px, py = project([f['ra'] for f in shown], [f['dec'] for f in shown], ra0, dec0)
    x0, x1 = px.min() - PAD_DEG, px.max() + PAD_DEG
    y0, y1 = py.min() - PAD_DEG, py.max() + PAD_DEG
    # the axes box is cut to the shape of the sky it holds, so a degree is the same both ways
    width = 11.0
    box_w = 0.82 * width
    box_h = min(max(box_w * (y1 - y0) / (x1 - x0), 5.0), 13.0)
    grow = box_h / box_w * (x1 - x0) - (y1 - y0)
    if grow > 0:
        y0, y1 = y0 - grow / 2, y1 + grow / 2
    else:
        grow = box_w / box_h * (y1 - y0) - (x1 - x0)
        x0, x1 = x0 - grow / 2, x1 + grow / 2
    total = box_h + 1.7
    fig = plt.figure(figsize=(width, total))
    ax = fig.add_axes([0.06, 1.3 / total, 0.82, box_h / total])
    cax = fig.add_axes([0.90, 1.3 / total, 0.015, box_h / total])
    ax.set_xlim(x1, x0)          # east to the left
    ax.set_ylim(y0, y1)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ('top', 'right'):
        ax.spines[side].set_visible(True)
    fig.canvas.draw()

    # graticule, labelled where it leaves the bottom and the left edge
    step = 5 if max(x1 - x0, y1 - y0) < 70 else 10
    for ra in np.arange(0, 360, step):
        dec = np.arange(-88.0, 88.5, 0.5)
        gx, gy = project(np.full(dec.size, ra), dec, ra0, dec0)
        ax.plot(gx, gy, color='0.85', lw=0.5, zorder=1)
        at = crossing(gx, gy, 1, y0)
        if at is not None and x0 < at < x1:
            ax.annotate(ra_label(ra), (at, y0), xytext=(0, -3), textcoords='offset points',
                        ha='center', va='top', fontsize=7, color='0.35')
    for dec in np.arange(-85, 86, step):
        ra = ra0 + np.arange(-179.0, 179.5, 0.5)
        gx, gy = project(ra, np.full(ra.size, dec), ra0, dec0)
        ax.plot(gx, gy, color='0.85', lw=0.5, zorder=1)
        at = crossing(gx, gy, 0, x1)
        if at is not None and y0 < at < y1:
            ax.annotate(f'{dec:+d}°', (x1, at), xytext=(-3, 0), textcoords='offset points',
                        ha='right', va='center', fontsize=7, color='0.35')
    lon = np.arange(0.0, 360.5, 0.5)
    for b in (-5, 0, 5):
        ra, dec = galactic_to_icrs(lon, np.full(lon.size, b))
        gx, gy = project(ra, dec, ra0, dec0)
        gx[1:][np.hypot(np.diff(gx), np.diff(gy)) > 20] = np.nan     # no line across the far side
        ax.plot(gx, gy, color=PLANE, lw=1.4 if b == 0 else 0.8, ls='-' if b == 0 else '--', zorder=2)

    # everything below is laid out in points, then turned back into sky offsets
    to_pt = 72.0 / fig.dpi
    xy = [list(p * to_pt) for p in ax.transData.transform(np.column_stack([px, py]))]
    radii = [RING_PT + 1 if f['dropped'] else MARK_PT + 2 for f in shown]
    moved = spread(xy, radii)
    back = ax.transData.inverted()
    pos = back.transform(np.array(xy) / to_pt)
    index = {f['name']: i for i, f in enumerate(shown)}

    for field, names in pairs.items():
        for name in names:
            if field in index and name in index:
                a, b = pos[index[field]], pos[index[name]]
                ax.plot([a[0], b[0]], [a[1], b[1]], color='0.55', lw=0.6, zorder=3)
    for role, marker in MARKERS.items():
        rows = [i for i, f in enumerate(shown) if f['role'] == role]
        if rows:
            marks = ax.scatter(pos[rows, 0], pos[rows, 1], c=[shown[i]['flagged'] for i in rows], cmap='Blues',
                               vmin=0, vmax=1, marker=marker, s=(2 * MARK_PT) ** 2 * (1.25 if role != 'science' else 1),
                               edgecolors='#1a1a1a', linewidths=0.7, zorder=5)
    for i, f in enumerate(shown):
        if f['dropped']:
            ax.scatter(pos[i, 0], pos[i, 1], s=(2 * RING_PT) ** 2, facecolors='none', edgecolors=RING,
                       linewidths=1.5, linestyles='-' if f['dropped'] == f['n_sub'] else ':', zorder=6)

    # every field is named; the dropped ones choose their spot first
    corners = ax.transData.transform([[x1, y0], [x0, y1]]) * to_pt
    frame = (corners[0][0] + 2, corners[0][1] + 2, corners[1][0] - 2, corners[1][1] - 2)
    taken = [(p[0] - r, p[1] - r, p[0] + r, p[1] + r) for p, r in zip(xy, radii)]
    order = sorted(range(len(shown)), key=lambda i: (-shown[i]['dropped'], shown[i]['role'] == 'science'))
    for i in order:
        f = shown[i]
        spot = place_label(xy[i][0], xy[i][1], radii[i] + 1.5, f['name'], taken, frame)
        if spot is None:
            continue
        sx, sy, away = spot
        color = RING if f['dropped'] else '#1a1a1a' if f['role'] == 'science' else '0.4'
        tx, ty = back.transform([sx / to_pt, sy / to_pt])
        ax.text(tx, ty, f['name'], fontsize=FONT_PT, color=color, ha='left', va='bottom', zorder=7)
        if away:
            w, h = 0.6 * FONT_PT * len(f['name']), 1.25 * FONT_PT
            ex = min(max(xy[i][0], sx), sx + w)
            ey = min(max(xy[i][1], sy), sy + h)
            end = back.transform([ex / to_pt, ey / to_pt])
            ax.plot([pos[i, 0], end[0]], [pos[i, 1], end[1]], color='0.6', lw=0.4, zorder=4)

    fig.colorbar(marks, cax=cax, label='flagged fraction, mean of the subbands')
    handles = []
    for role, marker in MARKERS.items():
        if any(f['role'] == role for f in shown):
            handles.append(Line2D([], [], marker=marker, ls='', mfc='#6baed6', mec='#1a1a1a', ms=7,
                                  label=ROLE_LABELS[role]))
    for style, label in ((':', 'some subbands not imaged'), ('-', 'no subband imaged')):
        handles.append(ax.scatter([], [], s=(2 * RING_PT) ** 2 * 0.6, facecolors='none', edgecolors=RING,
                                  linewidths=1.5, linestyles=style, label=label))
    handles.append(Line2D([], [], color='0.55', lw=0.8, label='target to its calibrator'))
    handles.append(Line2D([], [], color=PLANE, lw=1.4, label='Galactic plane, dashed at b = ±5°'))
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.47, 0.1 / total))
    note = 'ICRS, east to the left.'
    if moved:
        note += f' {moved} fields closer together than their marks are drawn slightly apart.'
    fig.text(0.06, 0.85 / total, note, fontsize=7, color='0.35')
    fig.suptitle(title or 'Science targets and the calibrators nearest them in time', y=1 - 0.12 / total)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


INSIDE = '#0072B2'
OUTSIDE = '#E69F00'
MISSED = '#C0392B'
AIM = '0.55'
INK = '#1a1a1a'


def centre_style(centre):
    """Marker of a scheduled phase centre: round and blue inside its ellipse,
    square and orange outside; full when imaged, half when the data gave no
    image, hollow when its file is not in the data"""
    colour = INSIDE if centre['inside'] else OUTSIDE
    style = dict(marker='o' if centre['inside'] else 's', ms=8, mec=colour, mew=1.6, mfc=colour)
    if not centre['on_disk']:
        style['mfc'] = 'white'
    elif centre['class'] == 'no data':
        style['fillstyle'] = 'left'
        style['markerfacecoloralt'] = 'white'
    return style


def fermi_sheet(panels, out, circle_arcmin, with_selected=False, title=None):
    """One panel per Fermi source: its 95% ellipse, each pointing with the
    circle its phase centres were taken from, and every scheduled centre.
    ``panels`` come from ``association.selection_panels``."""
    if not panels:
        return None
    plt = mpl()
    from matplotlib.patches import Ellipse, Circle
    from matplotlib.lines import Line2D
    ncol = min(5, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    legend_in = 1.9
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.7 * nrow + legend_in), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    count = {'inside': 0, 'outside': 0, 'far': 0, 'beside': 0}
    for ax, panel in zip(axes.ravel(), panels):
        ax.set_axis_on()
        ax.grid(False)
        reach = 0.5
        if panel['conf95'] is not None:
            major, minor, pa = panel['conf95'][0] * 60, panel['conf95'][1] * 60, panel['conf95'][2]
            ax.add_patch(Ellipse((0, 0), width=2 * major, height=2 * minor, angle=90 - pa, fc=INSIDE,
                                 alpha=0.08, ec='none'))
            ax.add_patch(Ellipse((0, 0), width=2 * major, height=2 * minor, angle=90 - pa, fill=False,
                                 ec=INK, lw=1.3))
            reach = max(reach, major)
        for name, ra, dec in panel['pointings']:
            east, north = project(ra, dec, panel['ra'], panel['dec'])
            east, north = float(east) * 60, float(north) * 60
            ax.add_patch(Circle((east, north), circle_arcmin, fill=False, ec=AIM, lw=1.0, ls='--'))
            ax.plot(east, north, '+', color=AIM, ms=9, mew=1.2, zorder=1)
            reach = max(reach, abs(east) + circle_arcmin, abs(north) + circle_arcmin)
        beside = [m['beside'] for m in panel['missed'] if m['beside']]
        count['beside'] += len(beside)
        for missed in panel['missed']:
            if missed['beside']:
                continue
            east, north = project(missed['ra'], missed['dec'], panel['ra'], panel['dec'])
            east, north = float(east) * 60, float(north) * 60
            ax.plot(east, north, 'x', color=MISSED, ms=8, mew=2.0, zorder=4)
            reach = max(reach, abs(east), abs(north))
            count['far'] += 1
        for centre in panel['centres']:
            east, north = project(centre['ra'], centre['dec'], panel['ra'], panel['dec'])
            east, north = float(east) * 60, float(north) * 60
            ax.plot(east, north, ls='', zorder=5, **centre_style(centre))
            if centre['name'] in beside:
                ax.plot(east, north, ls='', marker='D', ms=13, mec=MISSED, mfc='none', mew=1.6, zorder=6)
            if centre['class'] in ('detected', 'marginal'):
                ax.plot(east, north, ls='', marker='o', ms=16, mec=INK, mfc='none', zorder=6,
                        mew=1.4 if centre['class'] == 'detected' else 0.7)
            ax.annotate(centre['name'], (east, north), xytext=(6, 5), textcoords='offset points',
                        fontsize=6, color=INK, zorder=7)
            count['inside' if centre['inside'] else 'outside'] += 1
        reach *= 1.08
        ax.set_xlim(reach, -reach)        # east to the left
        ax.set_ylim(-reach, reach)
        ax.set_aspect('equal')
        aims = ', '.join(p[0] for p in panel['pointings'])
        ax.set_title(f"{panel['name']}\npointing{'s' if len(panel['pointings']) > 1 else ''} {aims}", fontsize=8)
        ax.tick_params(labelsize=6.5)
    handles = [
        Line2D([], [], color=INK, lw=1.3, label='Fermi 95% ellipse: the selection chose the VLASS sources inside it'),
        Line2D([], [], color=AIM, lw=1.0, ls='--', marker='+', ms=9,
               label=f'pointing and the {circle_arcmin:.0f} arcmin circle its phase centres were taken from'),
        Line2D([], [], ls='', marker='o', ms=8, mec=INSIDE, mfc=INSIDE,
               label=f"phase centre inside its ellipse ({count['inside']})"),
        Line2D([], [], ls='', marker='s', ms=8, mec=OUTSIDE, mfc=OUTSIDE,
               label=f"phase centre outside its ellipse, not part of the selection ({count['outside']})"),
        Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='0.3', label='full: imaged'),
        Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='0.3', mew=1.6, fillstyle='left',
               markerfacecoloralt='white', label='half: in the data, no image'),
        Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='white', mew=1.6,
               label='hollow: in a correlator file that is not in the data'),
        Line2D([], [], ls='', marker='o', ms=14, mec=INK, mfc='none', mew=1.4, label='detected, thin ring marginal'),
    ]
    if with_selected:
        handles.append(Line2D([], [], ls='', marker='x', ms=8, mec=MISSED, mew=2.0,
                              label=f"selected source with no phase centre ({count['far']})"))
        handles.append(Line2D([], [], ls='', marker='D', ms=11, mec=MISSED, mfc='none', mew=1.6,
                              label=f"this centre took the place of a selected source beside it ({count['beside']})"))
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.suptitle((title or 'Scheduled phase centres and their Fermi ellipses')
                 + '\narcmin from the Fermi position, east to the left', fontsize=11)
    height = 3.7 * nrow + legend_in
    fig.tight_layout(rect=(0, legend_in / height, 1, 1 - 0.25 / height), h_pad=2.6)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
