"""Plots of the images: the per-split quicklook and the catalog step's
detections sheet, band offsets, peak positions, rms check and peak histograms."""

import textwrap

import numpy as np

from ..classes import FOUND, NONE
from .style import mpl, ant_color, class_fill, LOWER, UPPER, SUBBAND_COLORS, INK, QUIET, TEXT_FLOOR_PT


def beam_patch(beam, xy, color):
    """The measured beam (minor, major, sky PA) as an ellipse in a panel
    whose x is east and y is north: the major axis points PA east of north"""
    from matplotlib.patches import Ellipse
    minor, major, pa = beam
    return Ellipse(xy, width=major, height=minor, angle=90 - pa, fill=False, ec=color, lw=1.2)


def uv_panel(ax, uv, beam=None):
    """uv coverage of one split: both conjugates, colored by the outer
    antenna and labeled once per baseline, with the beam's long axis dashed
    through the origin (the direction with the least coverage)"""
    u, v, a1, a2, names = uv['u'], uv['v'], uv['a1'], uv['a2'], uv['names']
    lim = 1.08 * max(float(np.abs(u).max()), float(np.abs(v).max()), 1e-6)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m = (a1 == i) & (a2 == j)
            if not m.any():
                continue
            color = ant_color(j)
            ax.plot(np.r_[u[m], -u[m]], np.r_[v[m], -v[m]], '.', ms=2, color=color, alpha=0.7)
            k = int(np.argmax(np.hypot(u[m], v[m])))
            ax.annotate(f'{names[i]}-{names[j]}', (u[m][k], v[m][k]), xytext=(3, 3),
                        textcoords='offset points', fontsize=6.5, color=color)
    if beam:
        d = np.radians(beam[2])
        ax.plot([-lim * np.sin(d), lim * np.sin(d)], [-lim * np.cos(d), lim * np.cos(d)], '--',
                color='#1a1a1a', lw=0.8, alpha=0.6)
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('u (Mλ)')
    ax.set_ylabel('v (Mλ)')
    ax.set_title(f'uv coverage, {len(u)} unflagged rows' + (', beam long axis dashed' if beam else ''), fontsize=9)


def image_quicklook(image, psf, cell_mas, peak_xy, out, beam=None, uv=None, title=None, box_px=96):
    """Four panels: the whole box block-max downsampled with the peak boxed
    and the phase center ringed; the image around its peak at native
    resolution with the phase center ringed and the beam drawn in the
    corner; the PSF at the same scale with the measured beam over it; and
    the uv coverage. East is left. The cell is a third of the beam minor
    axis, so the zoom is kept small."""
    plt = mpl()
    n = image.shape[0]
    c = n // 2
    px, py = peak_xy
    h = box_px // 2
    x0, x1 = max(px - h, 0), min(px + h, n)
    y0, y1 = max(py - h, 0), min(py + h, n)
    cut = image[y0:y1, x0:x1] * 1e3
    pc = psf.shape[0] // 2
    hp = min(h, pc)
    psf_cut = psf[pc - hp:pc + hp + 1, pc - hp:pc + hp + 1]
    k = max(n // 400, 1)
    m = (n // k) * k
    blocks = image[:m, :m].reshape(m // k, k, m // k, k).max(axis=(1, 3)) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.2))
    ax_field, ax_zoom, ax_psf, ax_uv = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    ax_field.imshow(blocks, origin='lower', cmap='inferno',
                    extent=[c * cell_mas, (c - m) * cell_mas, -c * cell_mas, (m - c) * cell_mas])
    ax_field.plot((c - px) * cell_mas, (py - c) * cell_mas, 's', mfc='none', mec='cyan', ms=12)
    ax_field.plot(0, 0, 'o', mfc='none', mec='cyan', ms=9, mew=1.0)
    ax_field.set_title(f'whole box, block max over {k} px', fontsize=9)
    ax_field.set_xlabel('mas east of the phase center')
    ax_field.set_ylabel('mas north')

    vmax = float(np.nanmax(cut))
    extent = [(c - x0) * cell_mas, (c - x1) * cell_mas, (y0 - c) * cell_mas, (y1 - c) * cell_mas]
    ax_zoom.imshow(cut, origin='lower', cmap='inferno', vmin=-0.3 * vmax, vmax=vmax, extent=extent)
    ax_zoom.plot(0, 0, 'o', mfc='none', mec='cyan', ms=22, mew=1.2)
    ax_zoom.set_xlim(extent[0], extent[1])
    ax_zoom.set_ylim(extent[2], extent[3])
    if beam:
        corner = (extent[0] - 0.14 * (extent[0] - extent[1]), extent[2] + 0.14 * (extent[3] - extent[2]))
        ax_zoom.add_patch(beam_patch(beam, corner, 'white'))
    ax_zoom.set_title(f'around the peak (mJy), {box_px} px', fontsize=9)
    ax_zoom.set_xlabel('mas east of the phase center')

    ax_psf.imshow(psf_cut, origin='lower', cmap='RdBu_r', vmin=-1, vmax=1,
                  extent=[hp * cell_mas, -hp * cell_mas, -hp * cell_mas, hp * cell_mas])
    if beam:
        ax_psf.add_patch(beam_patch(beam, (0, 0), '#1a1a1a'))
    ax_psf.set_title('PSF at the same scale' + (', measured beam drawn' if beam else ''), fontsize=9)
    ax_psf.set_xlabel('mas')
    ax_psf.set_ylabel('mas')

    if uv:
        uv_panel(ax_uv, uv, beam)
    else:
        ax_uv.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=9, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


HIST_REACH = 2.0          # the peak histogram's axis ends at this times its noise scale
PANEL_IN = 1.4            # side of a detections-sheet panel, inches
LEGEND_CHARS = 80         # the detections sheet wraps a legend entry to this many characters, its width
FIELDS_PER_ROW = 2        # fields side by side on the detections sheet, which keeps it under style.PRINT_WIDTH_IN
SCALE_BARS = (1, 2, 5, 10, 20, 50, 100, 200, 500)    # mas; the longest under half a panel's half-width is drawn


def scale_bar(ax, half):
    """A labeled bar in the lower right of a panel ``half`` mas to each side"""
    length = SCALE_BARS[0]
    for value in SCALE_BARS:
        if value <= 0.5 * half:
            length = value
    x0, y0 = -0.9 * half, -0.86 * half
    ax.plot([x0, x0 + length], [y0, y0], color='white', lw=1.4)
    ax.text(x0 + length / 2, y0 + 0.05 * half, f'{length} mas', color='white', fontsize=TEXT_FLOOR_PT, ha='center', va='bottom')


MATCH_GREEN = '#7CFC00'     # the match ellipse on an image panel


def detection_panel(ax, row, band):
    """One subband of one source: the image around the source's position, the
    ring on the peak counted in this band, the beam and a scale bar. ``row`` and ``band`` are as ``detections_sheet`` takes them."""
    from astropy.io import fits as pyfits
    from matplotlib.patches import Ellipse
    half = row['half']
    east0, north0 = row['center']
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_linewidth(0.5)
    ax.set_title(band['label'], fontsize=6.2, pad=2.5)
    ax.set_xlim(half, -half)
    ax.set_ylim(-half, half)
    ax.set_facecolor('0.9')
    cut = None
    if band.get('fits'):
        data = np.squeeze(pyfits.getdata(band['fits']))
        cell = band['cell']
        xc = band['origin'][0] - east0 / cell          # the common center in this band's pixels
        yc = band['origin'][1] + north0 / cell
        h = int(np.ceil(half / cell))
        x_lo, x_hi = max(int(round(xc)) - h, 0), min(int(round(xc)) + h + 1, data.shape[1])
        y_lo, y_hi = max(int(round(yc)) - h, 0), min(int(round(yc)) + h + 1, data.shape[0])
        if x_hi > x_lo and y_hi > y_lo:    # else this band's cutout does not reach the common center
            cut = data[y_lo:y_hi, x_lo:x_hi] * 1e3
    if cut is None:
        ax.text(0, 0, band.get('blank', 'no image'), ha='center', va='center', fontsize=7, color='0.45')
        return
    extent = [(xc - x_lo + 0.5) * cell, (xc - x_hi + 0.5) * cell, (y_lo - yc - 0.5) * cell, (y_hi - yc - 0.5) * cell]
    ax.imshow(cut, origin='lower', cmap='inferno', extent=extent)
    ax.set_xlim(half, -half)
    ax.set_ylim(-half, half)
    if band.get('peak'):
        ax.plot(band['peak'][0] - east0, band['peak'][1] - north0, 'o', mfc='none', mec='cyan', ms=10, mew=0.8)
    if row.get('tolerance'):
        along, across, pa = row['tolerance']
        ax.add_patch(Ellipse((0, 0), width=2 * along, height=2 * across, angle=90 - pa,
                             fill=False, ec=MATCH_GREEN, lw=0.9))
    if band.get('beam'):
        ax.add_patch(beam_patch(band['beam'], (0.78 * half, -0.78 * half), 'white'))
    scale_bar(ax, half)


def detections_sheet(rows, out, classes, title=None, match=None):
    """One block per field with a detection or candidate: the panels of its
    subbands touching, centered on the same sky position at the same scale,
    so the peaks of the subbands can be compared. ``rows`` = [{'field',
    'class', 'center' (mas east, north of the phase center), 'half' (mas),
    'tolerance' (the match ellipse: semi-axes along and across the beam in
    mas, and its PA), 'bands': [{'label' (two short lines over the panel),
    'blank' (what a panel without a FITS says), 'fits', 'cell', 'origin'
    (pixel of the phase center in the FITS), 'peak' (mas east, north of the
    phase center), 'beam'}]}]. ``classes`` is the order of the classes: each
    starts on a new line under a rule with its name and count. The panels
    have no axes: north is up, east is left, and a bar gives the scale. The
    peak counted in each band is ringed (a band with ``peak`` None has no
    ring). ``match`` names the ellipse in the legend. Every panel is
    placed in inches, so the sheet grows with the fields and never stretches."""
    if not rows:
        return None
    plt = mpl()
    from matplotlib.lines import Line2D
    ncol = max(len(row['bands']) for row in rows)
    per_row = FIELDS_PER_ROW
    # where each block goes: (row, line, column), and the line each class opens
    placed = []
    opens = {}
    line = -1
    for kind in classes:
        column = per_row
        first = True
        for row in rows:
            if row['class'] != kind:
                continue
            if column == per_row:
                line += 1
                column = 0
            if first:
                opens[line] = kind
                first = False
            placed.append((row, line, column))
            column += 1
    nrow = line + 1
    left, right, top, bottom, between = 0.3, 0.3, 0.5, 1.05, 0.3     # the bottom holds the legend, a line per entry
    above, below, head = 0.55, 0.15, 0.5     # over a block: its name and band lines; under it; over a class: its heading
    block = ncol * PANEL_IN
    width = left + per_row * block + (per_row - 1) * between + right
    line_top = []                            # inches from the top of the sheet to the top of each line
    y = top
    for line in range(nrow):
        if line in opens:
            y += head
        line_top.append(y)
        y += above + PANEL_IN + below
    height = y + bottom
    fig = plt.figure(figsize=(width, height))
    for line, kind in opens.items():
        count = 0
        for row in rows:
            if row['class'] == kind:
                count += 1
        y_rule = 1 - (line_top[line] - 0.12) / height
        fig.add_artist(Line2D([left / width, 1 - right / width], [y_rule, y_rule], color='0.6', lw=0.8))
        fig.text(left / width, y_rule + 0.04 / height, f'{kind} ({count})', fontsize=10, fontweight='bold', va='bottom')
    for row, line, column in placed:
        x0 = left + column * (block + between)
        y0 = height - line_top[line] - above - PANEL_IN
        fig.text(x0 / width, (y0 + PANEL_IN + 0.3) / height, row['field'], fontsize=8.5, fontweight='bold', va='bottom')
        for j, band in enumerate(row['bands']):
            ax = fig.add_axes([(x0 + j * PANEL_IN) / width, y0 / height, PANEL_IN / width, PANEL_IN / height])
            detection_panel(ax, row, band)
    handles = [Line2D([], [], marker='o', ls='', mfc='none', mec='c', ms=8, label='the peak counted in each band'),
               Line2D([], [], color='0.3', lw=1.0, label='beam, lower left; north up, east left')]
    if match:
        handles.insert(0, Line2D([], [], color=MATCH_GREEN, lw=1.2, label=textwrap.fill(match, LEGEND_CHARS)))
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(left / width, 0.08 / height), ncol=1, frameon=False,
               fontsize=7.5)
    fig.suptitle(title or 'Detections', fontsize=10, y=1 - 0.2 / height)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


FOUND_MS = 6.5           # marker of a field with something found, in the scatter plots of the catalog step
QUIET_MS = 3.0           # and of one with nothing


def class_marker(kind, color):
    """Marker of a point of the catalog step's scatter plots: a field with
    something found is large and carries its class in the fill, as on the
    association plots; one with nothing is a small full dot."""
    fill = class_fill(kind, color)
    if fill is None:
        return {'marker': 'o', 'ms': QUIET_MS, 'mec': color, 'mfc': color, 'mew': 0.0}
    style = {'marker': 'o', 'ms': FOUND_MS, 'mec': color, 'mew': 1.2}
    style.update(fill)
    return style


def class_handles(kinds, nothing):
    """Legend entries, in ink, for the classes among ``kinds`` and for the
    small dot of a field with nothing found, labeled ``nothing``"""
    from matplotlib.lines import Line2D
    handles = []
    for kind in FOUND:
        if kind in kinds:
            handles.append(Line2D([], [], ls='', label=kind, **class_marker(kind, INK)))
    handles.append(Line2D([], [], ls='', label=nothing, **class_marker(NONE, INK)))
    return handles


LABEL_GAP = 0.065        # least distance between two labels of 11_peak_positions, in half-widths of the plot
MAX_LABELS = 12          # with more fields found than this, 11_peak_positions names none of them


def peak_positions(points, out, title=None):
    """Where the brightest pixel of every science image falls in its search
    box: noise peaks land anywhere, so a crowd at the center or along an edge
    is an artifact. ``points`` = [(field, subband, east mas, north mas, snr,
    class, box half-width arcsec)]; the color is the subband, a field with
    something found is large with its class in the fill, and named while
    there are few enough of them for the names to fit."""
    if not points:
        return None
    plt = mpl()
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    boxes = sorted(set(round(p[6], 2) for p in points))
    for box in (boxes[0], boxes[-1]):
        ax.plot([box, -box, -box, box, box], [-box, -box, box, box, -box], color=INK, lw=0.8, ls='--', alpha=0.6)
    named = {}        # one label per detected field, with the SNR of each subband
    kinds = set()
    for field, sb, east, north, snr, kind, box in points:
        found = kind in FOUND
        ax.plot(east / 1e3, north / 1e3, ls='', zorder=3 if found else 2, **class_marker(kind, SUBBAND_COLORS[sb]))
        kinds.add(kind)
        if found:
            named.setdefault(field, []).append((east / 1e3, north / 1e3, snr))
    edge = boxes[-1] * 1.08
    # labels from the top down, each at least a line below the one before, a thin line to its point
    order = sorted(named, key=lambda name: -named[name][0][1])
    labels = []
    last = None
    for field in order:
        spots = named[field]
        east, north = spots[0][0], spots[0][1]
        snrs = ', '.join(f'{s[2]:.1f}' for s in spots)
        y = north + 0.03 * edge
        if last is not None and y > last - LABEL_GAP * edge:
            y = last - LABEL_GAP * edge
        last = y
        labels.append((f'{field}: {snrs} sigma', east, north, y))
    # too many names stack up and run off the plot: then none is drawn, 11_detections has them all
    fits = len(labels) <= MAX_LABELS and (last is None or last > -edge)
    if fits:
        for text, east, north, y in labels:
            ax.annotate(text, (east, north), xytext=(east - 0.07 * edge, y), textcoords='data',
                        fontsize=7, va='center', arrowprops={'arrowstyle': '-', 'lw': 0.5, 'color': '#888888'})
    ax.plot(0, 0, '+', color='#1a1a1a', ms=10, mew=0.8)
    ax.set_xlim(edge, -edge)
    ax.set_ylim(-edge, edge)
    ax.set_aspect('equal')
    ax.set_xlabel('arcsec east of the phase center')
    ax.set_ylabel('arcsec north')
    handles = [plt.Line2D([], [], marker='o', ls='', ms=5, color=LOWER, label='lower'),
               plt.Line2D([], [], marker='o', ls='', ms=5, color=UPPER, label='upper')]
    handles += class_handles(kinds, 'small: nothing found')
    handles.append(plt.Line2D([], [], color=INK, lw=0.8, ls='--', alpha=0.6,
                              label=f'search box, {boxes[0]:g}" to {boxes[-1]:g}" half-width'))
    ax.legend(handles=handles, frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.set_title(title or 'Peak positions', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def band_offsets(points, out, majors, minors, title=None):
    """Every field with two imaged subbands by how far apart they put their
    brightest pixel, along and across the beam: a real source sits inside
    the curve drawn at ``majors`` and ``minors``, two unrelated noise peaks
    far outside. ``points`` =
    [(field, class, majors along, minors across)]"""
    if not points:
        return None
    plt = mpl()
    floor = 0.03          # log axes: an exact agreement is drawn here
    fig, ax = plt.subplots(figsize=(6.6, 5.8))
    n_noise = 0
    kinds = set()
    for field, kind, along, across in points:
        found = kind in FOUND
        if not found:
            n_noise += 1
        kinds.add(kind)
        x, y = max(across, floor), max(along, floor)
        ax.plot(x, y, ls='', zorder=3 if found else 2, **class_marker(kind, INK if found else QUIET))
        if found:
            ax.annotate(field, (x, y), xytext=(6, 4), textcoords='offset points', fontsize=7)
    t = np.linspace(0, np.pi / 2, 200)
    ax.plot(np.maximum(minors * np.sin(t), floor), np.maximum(majors * np.cos(t), floor), color='#2ca02c', lw=1.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('offset between the two subbands across the beam (minor axes)')
    ax.set_ylabel('offset along the beam (major axes)')
    handles = class_handles(kinds, f'small: nothing found, two unrelated noise peaks ({n_noise} fields)')
    handles[-1].set_color(QUIET)
    handles.append(plt.Line2D([], [], color='#2ca02c', lw=1.3,
                              label=f'{majors:g} major by {minors:g} minor axes of the larger beam'))
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc='lower right')
    ax.set_title(title or 'Band offsets', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


# where a name may sit against its point: offset in points, and the text's anchor
NAME_SIDES = [(-5, 2, 'right'), (5, 2, 'left'), (0, 6, 'center'), (-5, 10, 'right'), (5, 10, 'left'),
              (5, -9, 'left'), (-5, -9, 'right'), (0, -14, 'center')]


def place_names(ax, names, points, size=7, push=None):
    """Write each name beside its point, on the side where it covers the
    fewest points and earlier names. ``names`` = [(text, x, y)] and
    ``points`` = [(x, y)] in data coordinates; call once the axes are final.
    ``push`` = per name, points to move it further out, for a point with a
    ring around it."""
    scale = ax.figure.dpi / 72.0
    marks = ax.transData.transform(np.array(points))
    boxes = []
    for k, (text, x, y) in enumerate(names):
        out = push[k] if push else 0
        px, py = ax.transData.transform((x, y))
        w = 0.62 * size * len(text) * scale
        h = 1.2 * size * scale
        best = None
        for dx, dy, anchor in NAME_SIDES:
            if dx > 0:
                dx += out
            elif dx < 0:
                dx -= out
            elif dy > 0:
                dy += out
            else:
                dy -= out
            x0 = px + dx * scale
            if anchor == 'right':
                x0 -= w
            if anchor == 'center':
                x0 -= w / 2
            y0 = py + dy * scale
            hits = 0
            for mx, my in marks:
                if x0 - 3 <= mx <= x0 + w + 3 and y0 - 3 <= my <= y0 + h + 3:
                    hits += 1
            for bx, by, bw, bh in boxes:
                if x0 < bx + bw and bx < x0 + w and y0 < by + bh and by < y0 + h:
                    hits += 3
            if best is None or hits < best[0]:
                best = (hits, dx, dy, anchor, x0, y0)
        ax.annotate(text, (x, y), xytext=(best[1], best[2]), textcoords='offset points', fontsize=size, ha=best[3])
        boxes.append((best[4], best[5], w, h))


def rms_check(points, out, title=None):
    """Dirty-image rms against the rms predicted from the visibilities, one
    point per science split; ``points`` = [(field, subband, predicted, measured, class)].
    The color is the subband, and a field with something found is large
    with its class in the fill. Such a field, or one with a band a quarter
    off the prediction, is named once and its subbands are joined by a pale
    line."""
    if not points:
        return None
    plt = mpl()
    pale = '0.75'
    fig, ax = plt.subplots(figsize=(6, 5.6))
    by_field = {}
    names = []
    for field, sb, pred, rms, kind in points:
        by_field.setdefault(field, []).append((sb, pred, rms, kind))
    for field, bands in by_field.items():
        named = False
        for sb, pred, rms, kind in bands:
            if kind in FOUND or abs(rms / pred - 1) > 0.25:
                named = True
        if named:
            ax.plot([band[1] * 1e6 for band in bands], [band[2] * 1e6 for band in bands], color=pale, lw=1.0, zorder=1)
            far = max(bands, key=lambda band: abs(np.log(band[2] / band[1])))     # the band furthest off the line
            names.append((field, far[1] * 1e6, far[2] * 1e6))
        for sb, pred, rms, kind in bands:
            ax.plot(pred * 1e6, rms * 1e6, ls='', zorder=3 if kind in FOUND else 2,
                    **class_marker(kind, SUBBAND_COLORS[sb]))
    lo = min(min(p[2], p[3]) for p in points) * 1e6 * 0.8
    hi = max(max(p[2], p[3]) for p in points) * 1e6 * 1.25
    ax.plot([lo, hi], [lo, hi], color='#1a1a1a', lw=0.8, alpha=0.6, zorder=0)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('predicted natural-weighting rms (uJy)')
    ax.set_ylabel('dirty-image robust rms (uJy)')
    handles = [plt.Line2D([], [], marker='o', ls='', ms=5, color=LOWER, label='lower'),
               plt.Line2D([], [], marker='o', ls='', ms=5, color=UPPER, label='upper')]
    handles += class_handles({p[4] for p in points}, 'small: nothing found')
    handles.append(plt.Line2D([], [], color=pale, lw=1.0, label='the two subbands of a named field'))
    ax.legend(handles=handles, frameon=False, fontsize=8)
    ax.set_title(title or 'rms check', fontsize=9)
    fig.tight_layout()
    place_names(ax, names, [(p[2] * 1e6, p[3] * 1e6) for p in points])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def snr_hist(pos, neg, out, clean_snr, detect_snr, title=None):
    """Histograms of the brightest and the most negative pixel (sign flipped)
    of every science image in units of its rms, with the two thresholds. The
    axis ends at HIST_REACH times the larger of the detection threshold and
    the deepest negative peak, so a few bright sources do not squeeze the
    noise out of view; brighter images are counted in the last bin."""
    if not pos:
        return None
    plt = mpl()
    fig, ax = plt.subplots(figsize=(7, 4))
    reach = HIST_REACH * max(detect_snr, max(neg))
    top = min(max(max(pos), max(neg), detect_snr + 2), reach)
    bins = np.arange(3.0, top + 0.5, 0.25)
    last = float(bins[-1])
    beyond = 0
    for value in pos:
        if value > last:
            beyond += 1
    label = 'brightest pixel'
    if beyond:
        label += f' ({beyond} above {last:g} in the last bin)'
    ax.hist(neg, bins=bins, histtype='stepfilled', color='0.78', ec='0.5', lw=0.8,
            label='most negative pixel, sign flipped')
    ax.hist(np.minimum(pos, last - 0.01), bins=bins, histtype='step', lw=1.6, color=INK, label=label)
    drop = 0                                  # each label a line lower, so close thresholds stay readable
    for value, name in ((clean_snr, 'cleaned from'), (detect_snr, 'detected from')):
        ax.axvline(value, color='#1a1a1a', lw=0.8, ls='--', alpha=0.6)
        ax.annotate(f'{name} {value:g}', (value, 1), xytext=(3, -drop), textcoords='offset points',
                    xycoords=('data', 'axes fraction'), fontsize=7, va='top')
        drop += 10
    ax.set_xlabel('peak / robust rms')
    ax.set_ylabel('images')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_title(title or 'Peaks', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
