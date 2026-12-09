"""
The session on the sky: the map of the science targets and the calibrators
they take their fringe-fit solutions from, and the two sheets the association
draws, the phase centers in their Fermi ellipses and the likelihood ratio of
each detection term by term.
"""

import re

import numpy as np

from ..classes import DUAL, SINGLE, CANDIDATE, FOUND
from .. import schedule
from .images import place_names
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
    center; NaN on the far side of the sky"""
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

    center = np.sum([unit(f['ra'], f['dec']) for f in shown], axis=0)
    ra0 = np.degrees(np.arctan2(center[1], center[0])) % 360
    dec0 = np.degrees(np.arctan2(center[2], np.hypot(center[0], center[1])))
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

    # graticule, labeled where it leaves the bottom and the left edge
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


def center_style(center):
    """Marker of a scheduled phase center: round and blue inside its ellipse,
    square and orange outside; full when imaged, half when the data gave no
    image, hollow when its file is not in the data"""
    color = INSIDE if center['inside'] else OUTSIDE
    style = dict(marker='o' if center['inside'] else 's', ms=8, mec=color, mew=1.6, mfc=color)
    if not center['on_disk']:
        style['mfc'] = 'white'
    elif center['class'] == 'no data':
        style['fillstyle'] = 'left'
        style['markerfacecoloralt'] = 'white'
    return style


# rings around a found center, per class: (diameter in points, line style)
RINGS = {DUAL: [(15, '-'), (21, '-')], SINGLE: [(16, '-')], CANDIDATE: [(16, '--')]}
RING_PUSH = {DUAL: 7, SINGLE: 4, CANDIDATE: 4}     # points a name moves out to clear the rings
BESIDE_PUSH = 5                                    # and to clear the diamond
TOUCH = 0.04           # centers closer than this fraction of a panel's width are drawn on each other
LINE_IN = 0.14         # height of one title line, inches


def class_rings(ax, x, y, kind):
    """The rings of a found class around a point: two for a dual-band
    detection, one for a single-band detection, one dashed for a candidate"""
    drawn = []
    for size, style in RINGS[kind]:
        drawn.append(ax.scatter(x, y, s=size ** 2, facecolors='none', edgecolors=INK, linewidths=1.3,
                                linestyles=[style], zorder=6))
    return tuple(drawn)


def pointing_number(name):
    """'P211' from the field name 'P211P00'; '' for a field not named that way"""
    m = re.match(r'(P\d+)P\d+$', name)
    if m:
        return m.group(1)
    return ''


def panel_names(panel):
    """How a panel names its pointings and centers: (title line, {field: label}).
    The title gives each pointing with the number its fields carry. Where every
    center of the panel has the same number, a center is labeled by its own
    number alone ('00' for P211P00); otherwise the centers keep their full names."""
    parts = []
    for pointing in panel['pointings']:
        numbers = []
        for center in panel['centers']:
            number = pointing_number(center['name'])
            if center['pointing'] == pointing[0] and number and number not in numbers:
                numbers.append(number)
        if numbers:
            parts.append(f"{' '.join(numbers)} ({pointing[0]})")
        else:
            parts.append(pointing[0])
    line = f"pointing{'s' if len(parts) > 1 else ''} {', '.join(parts)}"
    shared = set()
    for center in panel['centers']:
        shared.add(pointing_number(center['name']))
    labels = {}
    for center in panel['centers']:
        name = center['name']
        if len(shared) == 1 and '' not in shared:
            labels[name] = name[len(pointing_number(name)) + 1:]
        else:
            labels[name] = name
    return line, labels


def grid_columns(count, least):
    """Columns for a sheet of ``count`` panels: ``least`` for a small sheet,
    then as many columns as rows, so a large sheet stays near square"""
    square = int(np.ceil(np.sqrt(count)))
    return min(count, max(least, square))


def fermi_panel(ax, panel, circle_arcmin, labels, sigma_per_95=None):
    """One Fermi source on ``ax``, in arcmin from its position: the 95%
    ellipse, the circle of each pointing, the selected sources left without
    a center, and every scheduled center, ringed by class where something was
    found. ``labels`` = {field: the name to write beside it}. Given
    ``sigma_per_95``, the 1 sigma ellipse is drawn dot-dashed, to tell it
    from the dashed circle of a pointing. Returns (names,
    marks, pushes) for ``place_names``, called once the figure is final."""
    from matplotlib.patches import Ellipse, Circle
    ax.grid(False)
    reach = 0.5
    if panel['conf95'] is not None:
        major, minor, pa = panel['conf95'][0] * 60, panel['conf95'][1] * 60, panel['conf95'][2]
        ax.add_patch(Ellipse((0, 0), width=2 * major, height=2 * minor, angle=90 - pa, fc=INSIDE,
                             alpha=0.08, ec='none'))
        ax.add_patch(Ellipse((0, 0), width=2 * major, height=2 * minor, angle=90 - pa, fill=False,
                             ec=INK, lw=1.3))
        if sigma_per_95:
            ax.add_patch(Ellipse((0, 0), width=2 * major / sigma_per_95, height=2 * minor / sigma_per_95,
                                 angle=90 - pa, fill=False, ec=INK, lw=0.9, ls='-.'))
        reach = max(reach, major)
    for name, ra, dec in panel['pointings']:
        east, north = project(ra, dec, panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        # the circle alone: a pointing sits on one of its phase centers, so a mark there would be hidden
        ax.add_patch(Circle((east, north), circle_arcmin, fill=False, ec=AIM, lw=1.0, ls='--'))
        reach = max(reach, abs(east) + circle_arcmin, abs(north) + circle_arcmin)
    names, marks, pushes = [], [], []
    beside = [m['beside'] for m in panel['missed'] if m['beside']]
    for missed in panel['missed']:
        if missed['beside']:
            continue
        east, north = project(missed['ra'], missed['dec'], panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        ax.plot(east, north, 'x', color=MISSED, ms=8, mew=2.0, zorder=4)
        marks.append((east, north))
        reach = max(reach, abs(east), abs(north))
    for center in panel['centers']:
        east, north = project(center['ra'], center['dec'], panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        ax.plot(east, north, ls='', zorder=5, **center_style(center))
        push = 0
        if center['name'] in beside:
            ax.plot(east, north, ls='', marker='D', ms=13, mec=MISSED, mfc='none', mew=1.6, zorder=6)
            push = BESIDE_PUSH
        if center['class'] in FOUND:
            class_rings(ax, east, north, center['class'])
            push = RING_PUSH[center['class']]
        names.append((labels[center['name']], east, north))
        marks.append((east, north))
        pushes.append(push)
    # a center drawn on a ringed one is named as far out as that one
    near = TOUCH * 2 * reach
    for i in range(len(names)):
        for j in range(len(names)):
            apart = np.hypot(names[i][1] - names[j][1], names[i][2] - names[j][2])
            if apart < near and pushes[j] > pushes[i]:
                pushes[i] = pushes[j]
    reach *= 1.08
    ax.set_xlim(reach, -reach)        # east to the left
    ax.set_ylim(-reach, reach)
    ax.set_aspect('equal')
    return names, marks, pushes


def fermi_sheet(panels, out, circle_arcmin, with_selected=False, title=None):
    """One panel per Fermi source: its 95% ellipse, the circle around each
    pointing that its phase centers were taken from, and every scheduled center,
    ringed by class where something was found. ``panels`` come from
    ``association.selection_panels``."""
    if not panels:
        return None
    plt = mpl()
    from matplotlib.lines import Line2D
    ncol = grid_columns(len(panels), 5)
    nrow = int(np.ceil(len(panels) / ncol))
    legend_in = 2.3
    # room above every panel for the class lines of the panel that has the most
    class_lines = 0
    for panel in panels:
        class_lines = max(class_lines, sum(c['class'] in FOUND for c in panel['centers']))
    height = (3.7 + LINE_IN * class_lines) * nrow + legend_in
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, height), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    count = {'inside': 0, 'outside': 0, 'far': 0, 'beside': 0, DUAL: 0, SINGLE: 0, CANDIDATE: 0}
    to_name = []
    for ax, panel in zip(axes.ravel(), panels):
        ax.set_axis_on()
        title_line, labels = panel_names(panel)
        to_name.append((ax,) + fermi_panel(ax, panel, circle_arcmin, labels))
        found = []
        for missed in panel['missed']:
            count['beside' if missed['beside'] else 'far'] += 1
        for center in panel['centers']:
            count['inside' if center['inside'] else 'outside'] += 1
            if center['class'] in FOUND:
                found.append(f"{center['name']}: {center['class']}")
                count[center['class']] += 1
        ax.set_title(f"{panel['name']}\n{title_line}", fontsize=8, pad=6 + 10 * len(found))
        if found:
            ax.annotate('\n'.join(found), (0.5, 1.0), xycoords='axes fraction', xytext=(0, 4),
                        textcoords='offset points', ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax.tick_params(labelsize=6.5)
    handles = [
        Line2D([], [], color=INK, lw=1.3, label='Fermi 95% ellipse: the selection chose the VLASS sources inside it'),
        Line2D([], [], color=AIM, lw=1.0, ls='--', label='Pointing FoV'),
        Line2D([], [], ls='', marker='o', ms=8, mec=INSIDE, mfc=INSIDE,
               label=f"phase center inside its ellipse ({count['inside']})"),
        Line2D([], [], ls='', marker='s', ms=8, mec=OUTSIDE, mfc=OUTSIDE,
               label=f"phase center outside its ellipse, not part of the selection ({count['outside']})"),
    ]
    if with_selected:
        handles.append(Line2D([], [], ls='', marker='x', ms=8, mec=MISSED, mew=2.0,
                              label=f"selected source with no phase center ({count['far']})"))
        handles.append(Line2D([], [], ls='', marker='D', ms=11, mec=MISSED, mfc='none', mew=1.6,
                              label=f"this center took the place of a selected source beside it ({count['beside']})"))
    handles.append(Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='0.3', label='full: imaged'))
    handles.append(Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='0.3', mew=1.6, fillstyle='left',
                          markerfacecoloralt='white', label='half: in the data, no image'))
    handles.append(Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='white', mew=1.6,
                          label='hollow: in a correlator file that is not in the data'))
    texts = []
    for handle in handles:
        texts.append(handle.get_label())
    for kind in FOUND:
        handles.append(class_rings(axes[0, 0], [], [], kind))
        texts.append(f'{kind} ({count[kind]})')
    fig.legend(handles, texts, loc='lower center', ncol=2, frameon=False, fontsize=9, labelspacing=0.9)
    fig.suptitle((title or 'Scheduled phase centers and their Fermi ellipses')
                 + '\narcmin from the Fermi position, east to the left;'
                 + ' a center is labeled by its number alone where the panel has one pointing', fontsize=11)
    top = 0.25 + LINE_IN * class_lines
    fig.tight_layout(rect=(0, legend_in / height, 1, 1 - top / height), h_pad=2.6 + class_lines)
    fig.canvas.draw()                 # the panels take their final shape before the names are placed
    for ax, names, marks, pushes in to_name:
        place_names(ax, names, marks, size=6, push=pushes)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


RATIO_LINES = (0.1, 1.0, 10.0, 100.0)      # likelihood ratios drawn as diagonals in the terms panel


CROWD_PT = 6.0         # marker size where the sources are too many for rings and names


def crowd_style(center, kind):
    """Marker of a found source where rings and names would crowd: the color
    and shape of its center, a little smaller, and the class in the fill:
    full for a dual-band detection, half for a single-band detection, white
    for a single-band candidate"""
    color = INSIDE if center['inside'] else OUTSIDE
    style = dict(marker='o' if center['inside'] else 's', ms=CROWD_PT, mec=color, mew=1.3, mfc=color)
    if kind == SINGLE:
        style['fillstyle'] = 'left'
        style['markerfacecoloralt'] = 'white'
    elif kind == CANDIDATE:
        style['mfc'] = 'white'
    return style


def terms_panel(ax, items, cutoff=None, label_pt=7.5, tick_pt=6.5, crowded=False):
    """Every scored source on the two terms of its ratio, where equal ratios
    are diagonals. ``items`` = [(row of ``association.associate``, its center
    of ``association.selection_panels``)]. Given ``cutoff``, its diagonal is
    drawn heavy, and the sources under it are small, gray and not named.
    ``crowded`` drops the rings and the names: the class goes into the fill
    of a smaller marker (``crowd_style``). Returns (names, marks, pushes)
    for ``place_names``."""
    chance = [item[0]['expected_chance'] for item in items]
    term = [max(item[0]['position_term'], 1e-6) for item in items]
    x_lo, x_hi = min(chance) / 2.5, max(chance) * 2.5
    y_lo, y_hi = min(term) / 2.5, 1.6
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    for ratio in RATIO_LINES:
        if ratio == cutoff:           # the cutoff's own line is drawn below
            continue
        ax.plot([x_lo, x_hi], [ratio * x_lo, ratio * x_hi], color='0.6', lw=0.8, zorder=1)
        x_end = min(x_hi, y_hi / ratio) / 1.15
        if x_end > x_lo and ratio * x_end > y_lo:
            ax.annotate(f'LR = {ratio:g}', (x_end, ratio * x_end), xytext=(-2, -3), textcoords='offset points',
                        ha='right', va='top', fontsize=6.5, color='0.4')
    if cutoff:
        ax.plot([x_lo, x_hi], [cutoff * x_lo, cutoff * x_hi], color=INK, lw=1.6, zorder=2)
        x_end = min(x_hi, y_hi / cutoff) / 1.15
        if x_end > x_lo and cutoff * x_end > y_lo:
            ax.annotate(f'cutoff: LR = {cutoff:g}', (x_end, cutoff * x_end), xytext=(-2, -5), textcoords='offset points',
                        ha='right', va='top', fontsize=7.5, fontweight='bold', color=INK)
    names, marks, pushes = [], [], []
    for row, center in items:
        x, y = row['expected_chance'], max(row['position_term'], 1e-6)
        marks.append((x, y))
        if cutoff and row['lr'] < cutoff:
            ax.plot(x, y, ls='', marker='o', ms=4, mfc='0.72', mec='0.72', zorder=3)
            continue
        if crowded:
            ax.plot(x, y, ls='', zorder=5, **crowd_style(center, row['class']))
            continue
        ax.plot(x, y, ls='', zorder=5, **center_style(center))
        class_rings(ax, x, y, row['class'])
        names.append((row['field'], x, y))
        pushes.append(RING_PUSH[row['class']])
    ax.set_xlabel('chance sources expected in the 95% ellipse', fontsize=label_pt)
    ax.set_ylabel('position term exp(-n^2/2)', fontsize=label_pt)
    ax.tick_params(labelsize=tick_pt)
    return names, marks, pushes


def association_sheet(rows, panels, out, sigma_per_95, title=None):
    """One panel per scored field, best likelihood ratio first: the field in
    its Fermi 95% ellipse with the 1 sigma ellipse, and under it the terms of
    its ratio and the ratio by the older approach. A last panel puts every
    field on the two terms, where equal ratios are diagonals. ``rows`` come
    from ``association.associate``, ``panels`` from ``association.selection_panels``."""
    by_fermi = {}
    for panel in panels:
        by_fermi[panel['name']] = panel
    shown = []
    for row in rows:
        panel = by_fermi.get(row['fermi'])
        if panel is None or panel['conf95'] is None or row['lr'] is None:
            continue
        for center in panel['centers']:
            if center['name'] == row['field']:
                shown.append((row, panel, center))
    if not shown:
        return None
    shown.sort(key=lambda item: -item[0]['lr'])
    plt = mpl()
    from matplotlib.patches import Ellipse
    from matplotlib.lines import Line2D
    ncol = grid_columns(len(shown) + 1, 4)
    nrow = int(np.ceil((len(shown) + 1) / ncol))
    sky_in, text_in, top_in, bottom_in = 3.3, 1.05, 0.75, 1.45
    width = 3.6 * ncol
    height = (sky_in + text_in) * nrow + top_in + bottom_in
    fig, axes = plt.subplots(2 * nrow, ncol, figsize=(width, height), squeeze=False,
                             gridspec_kw={'height_ratios': [sky_in, text_in] * nrow})
    fig.subplots_adjust(left=0.7 / width, right=1 - 0.3 / width, top=1 - top_in / height, bottom=bottom_in / height,
                        hspace=0.16, wspace=0.28)
    for ax in axes.ravel():
        ax.set_axis_off()
    for k, (row, panel, center) in enumerate(shown):
        ax = axes[2 * (k // ncol), k % ncol]
        notes = axes[2 * (k // ncol) + 1, k % ncol]
        ax.set_axis_on()
        ax.grid(False)
        major, minor, pa = panel['conf95'][0] * 60, panel['conf95'][1] * 60, panel['conf95'][2]
        ax.add_patch(Ellipse((0, 0), width=2 * major, height=2 * minor, angle=90 - pa, fc=INSIDE, alpha=0.08,
                             ec='none'))
        ax.add_patch(Ellipse((0, 0), width=2 * major, height=2 * minor, angle=90 - pa, fill=False, ec=INK, lw=1.3))
        ax.add_patch(Ellipse((0, 0), width=2 * major / sigma_per_95, height=2 * minor / sigma_per_95,
                             angle=90 - pa, fill=False, ec=INK, lw=0.9, ls='-.'))
        east, north = project(center['ra'], center['dec'], panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        apart = float(np.hypot(east, north))
        ax.plot([0, east], [0, north], color=AIM, lw=0.8, zorder=2)
        ax.plot(0, 0, '+', color=INK, ms=9, mew=1.2, zorder=3)
        for other in panel['centers']:
            if other['name'] == center['name']:
                continue
            x, y = project(other['ra'], other['dec'], panel['ra'], panel['dec'])
            ax.plot(float(x) * 60, float(y) * 60, ls='', marker='o', ms=4, mfc='0.72', mec='0.72', zorder=3)
        ax.plot(east, north, ls='', zorder=5, **center_style(center))
        class_rings(ax, east, north, row['class'])
        reach = 1.12 * max(major, apart + 0.8)
        ax.set_xlim(reach, -reach)        # east to the left
        ax.set_ylim(-reach, reach)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=6.5)
        name = row['field']
        if row.get('source', 1) > 1:          # the second source of its field
            name += f" ({row['source']})"
        ax.set_title(f"{name}: {row['class']}", fontsize=8.5, fontweight='bold')
        lines = [row['fermi'],
                 f"peak {row['peak_mjy']:.2f} mJy, {row['sep_arcmin']:.2f} arcmin from the Fermi position",
                 f"n = {row['n']:.2f} position errors: position term {row['position_term']:.3g}",
                 f"{row['density_deg2']:.1f} brighter per sq. deg: {row['expected_chance']:.3g} in the ellipse by chance"]
        notes.text(0.0, 0.98, '\n'.join(lines), transform=notes.transAxes, va='top', fontsize=7.5, linespacing=1.45)
        notes.text(0.0, 0.26, f"LR = {row['position_term']:.3g} / {row['expected_chance']:.3g} = {row['lr']:.2f}",
                   transform=notes.transAxes, va='top', fontsize=9, fontweight='bold')
        notes.text(0.0, 0.06, f"older approach (Schinzel et al. 2017): {row['lr_disk']:.2f}", transform=notes.transAxes,
                   va='top', fontsize=7.5, color='0.35')

    # every field on its two terms
    k = len(shown)
    ax = axes[2 * (k // ncol), k % ncol]
    notes = axes[2 * (k // ncol) + 1, k % ncol]
    ax.set_axis_on()
    items = []
    for row, panel, center in shown:
        items.append((row, center))
    names, marks, pushes = terms_panel(ax, items)
    ax.set_title('The two terms of every ratio', fontsize=8.5, fontweight='bold')
    notes.text(0.0, 0.6, 'LR = position term / chance sources.\nUp is closer to the Fermi position,\n'
               'left is a brighter and so rarer source.', transform=notes.transAxes, va='top', fontsize=7.5,
               linespacing=1.45)

    handles = [
        Line2D([], [], color=INK, lw=1.3, label='Fermi 95% ellipse: chance sources are counted in it'),
        Line2D([], [], color=INK, lw=0.9, ls='-.', label='1 sigma ellipse: the position error that n is measured in'),
        Line2D([], [], ls='', marker='+', ms=9, mew=1.2, color=INK, label='Fermi position'),
        Line2D([], [], ls='', marker='o', ms=8, mec=INSIDE, mfc=INSIDE, label='field inside its 95% ellipse'),
        Line2D([], [], ls='', marker='s', ms=8, mec=OUTSIDE, mfc=OUTSIDE, label='field outside its 95% ellipse'),
        Line2D([], [], ls='', marker='o', ms=4, mec='0.72', mfc='0.72', label='other phase centers of the Fermi source'),
    ]
    texts = []
    for handle in handles:
        texts.append(handle.get_label())
    for kind in FOUND:
        handles.append(class_rings(axes[0, 0], [], [], kind))
        texts.append(kind)
    fig.legend(handles, texts, loc='lower center', ncol=3, frameon=False, fontsize=8.5, labelspacing=0.9,
               bbox_to_anchor=(0.5, 0.28 / height))
    fig.text(0.5, 0.12 / height, 'Background: counts of compact sources fitted between 0.18 and 5 Jy at 8 GHz '
             '(Schinzel et al. 2017) and extrapolated to these fluxes. Panels in arcmin from the Fermi position, '
             'east to the left.', ha='center', va='bottom', fontsize=7.5, color='0.35')
    fig.suptitle(title or 'The likelihood ratio of each detection, term by term', fontsize=11,
                 y=1 - 0.2 / height)
    fig.canvas.draw()                 # the panels take their final shape before the names are placed
    place_names(ax, names, marks, size=6.5, push=pushes)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
