"""The shortlist PDF: an overview of every scored source against the cutoff,
then a page per Fermi source with a map of its ellipse and phase centers over
a row for each of its sources that passed: the joint image, the uv coverage
and the numbers, in three squares that span the page.

Two colors carry the pages. Blue is a source on the shortlist, a possible
association; gray is everything else. A marker's fill is its class, full for
both bands and half for one, as on every other plot."""

import numpy as np

from .style import mpl, class_fill, INK, UPPER
from .images import detection_panel
from .sky import terms_panel, project, NAMED_MOST
from ..classes import FOUND, NO_DATA, DUAL
from ..schedule import pointing_number

PAGE_IN = (8.5, 11.0)     # every page, inches
MARGIN_IN = 0.6
MAP_IN = 3.7              # side of the map on a Fermi source's page
SQUARE_IN = (PAGE_IN[0] - 2 * MARGIN_IN) / 3    # a source's row is three of these, touching: image, uv coverage, numbers
PAD_IN = 0.09             # between the edge of the numbers' square and its text
ROWS_WITH_MAP = 2         # sources under the map; more go on pages of ROWS_PER_PAGE
ROWS_PER_PAGE = 3
LIST_MORE = 50            # lines of the list on a page of its own
LIST_LEAST = 10           # the list starts under the overview's panel only if this many lines fit there
LINE_IN = 0.17            # one line of a table
PANEL_IN = (4.6, 3.9)     # the overview's panel
MONO = 'monospace'        # the tables and the positions: digits under digits

SHORTLISTED = '#0072B2'   # a source at the cutoff or above
OTHER = '0.62'            # a source under it, and a phase center with nothing found
# The subbands on these pages. Everywhere else the lower one is the blue that
# here means "on the shortlist", so it takes another hue; the upper keeps its own.
BANDS = {'lower': '#009E73', 'upper': UPPER}
BAND_GHZ = {'lower': 4.4, 'upper': 7.6}
FOUND_PT = 9.0            # marker of a found source on a map
QUIET_PT = 3.5            # and of a phase center with nothing found
PANEL_PT = 6.0            # marker of a source on the overview's panel
UV_LIMIT = 240.0          # megawavelengths to each side of every uv panel: the longest VLBA baseline, 8611 km, is 227 at 7.9 GHz
UV_RINGS = (100, 200)
NOTE_CHARS = 46           # a source's note is cut to one line of this many characters, the width of its square


def axes_at(fig, left, top, width, height):
    """Axes placed in inches from the top left of the page"""
    return fig.add_axes([left / PAGE_IN[0], 1 - (top + height) / PAGE_IN[1], width / PAGE_IN[0], height / PAGE_IN[1]])


def text_at(fig, left, top, text, **style):
    """Text with its top at ``top`` inches from the top of the page"""
    style.setdefault('va', 'top')
    return fig.text(left / PAGE_IN[0], 1 - top / PAGE_IN[1], text, **style)


def page_number(fig, page, pages):
    text_at(fig, PAGE_IN[0] - MARGIN_IN, PAGE_IN[1] - 0.5, f'{page} / {pages}', fontsize=7, color='0.35', ha='right')


def number(value):
    """A table value as a float; None where the table is blank"""
    if value is None or value == '':
        return None
    return float(value)


def sexagesimal(ra, dec):
    """('17:30:59.1600', '-11:21:57.240') from degrees"""
    seconds = round(ra / 15.0 * 3600, 4)
    h = int(seconds // 3600)
    m = int((seconds - 3600 * h) // 60)
    s = seconds - 3600 * h - 60 * m
    arcsec = round(abs(dec) * 3600, 3)
    d = int(arcsec // 3600)
    am = int((arcsec - 3600 * d) // 60)
    asec = arcsec - 3600 * d - 60 * am
    sign = '-' if dec < 0 else '+'
    return f'{h:02d}:{m:02d}:{s:07.4f}', f'{sign}{d:02d}:{am:02d}:{asec:06.3f}'


def signed(value, digits=2):
    """A number with a true minus sign"""
    text = f'{abs(value):.{digits}f}'
    return '\u2212' + text if value < 0 else text


def band_text(row, band):
    """A band's flux as the catalog has it, a value or a limit, and the
    sigma of its fit in parentheses"""
    flux, err = number(row[f'{band}_flux']), number(row[f'{band}_flux_err'])
    snr = number(row[f'{band}_snr'])
    if flux is None:
        return 'no flux'
    if row[f'{band}_is_limit'] in (True, 'True'):
        text = f'under {flux * 1e3:.2f} mJy'
    elif err is None:
        text = f'{flux * 1e3:.2f} mJy'
    else:
        text = f'{flux * 1e3:.2f} ± {err * 1e3:.2f} mJy'
    if snr is None:
        return text
    return text + f'  ({snr:.1f}σ)' if snr < 10 else text + f'  ({snr:.0f}σ)'


def index_text(row):
    alpha, err = number(row['alpha']), number(row['alpha_err'])
    if alpha is None:
        return 'none, one band has no flux'
    if row['alpha_note'] == '<':
        return f'at most {signed(alpha)}'
    if row['alpha_note'] == '>':
        return f'at least {signed(alpha)}'
    return f'{signed(alpha)} ± {err:.2f}'


def beam_text(row):
    """What the primary beam took from an off-axis source's bands; nothing
    for a source on the axis"""
    gains = []
    for band in ('lower', 'upper'):
        gain = number(row.get(f'{band}_pb'))
        if gain is not None and gain < 0.995:
            gains.append(f'{band} {gain:.2f}')
    return ', '.join(gains)


def chance_text(row):
    """The chance sources of the ratio, and which flux they were counted
    above where that is not the upper band's own"""
    text = f"{row['expected_chance']:.3g} in the 95% ellipse"
    if row['flux_from'] != 'upper':
        text = f"{row['expected_chance']:.3g}, flux: {row['flux_from']}"
    return text


def note_line(note):
    """A catalog note on one line of the numbers' square, cut where it runs past it"""
    if len(note) <= NOTE_CHARS:
        return note
    return note[:NOTE_CHARS - 4].rstrip() + ' ...'


def number_lines(row):
    """The lines of a source's square: [(label, value, 'mono' or a band or None)]"""
    lines = []
    ra, dec = number(row['ra']), number(row['dec'])
    if ra is not None:
        ra_text, dec_text = sexagesimal(ra, dec)
        lines.append(('Position (ICRS)', ' ' + ra_text, 'mono'))
        lines.append(('', dec_text, 'mono'))
    for band in ('lower', 'upper'):
        lines.append((f'{BAND_GHZ[band]} GHz  {band}', band_text(row, band), band))
    lines.append(('Spectral index', index_text(row), None))
    if beam_text(row):
        lines.append(('Primary beam', beam_text(row), None))
    lines.append(('From Fermi', f"{row['sep_arcmin']:.2f}′  ({row['n']:.2f}σ)", None))
    lines.append(('Chance sources', chance_text(row), None))
    return lines


def mark_style(kind, passes, size=FOUND_PT):
    """Marker of a found source: blue on the shortlist and gray under the
    cutoff, its class in the fill"""
    color = SHORTLISTED if passes else OTHER
    style = dict(marker='o', ms=size, mec=color, mew=1.4)
    style.update(class_fill(kind, color) or {'mfc': color})
    return style


def panel_mark(row, passes, size):
    return mark_style(row['class'], passes, size)


def legend_handles(cutoff, size=FOUND_PT, quiet=True):
    """The legend of a map or of the overview's panel: the same entries in
    the same order on every page"""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls='', **mark_style(DUAL, True, size)),
               Line2D([], [], ls='', **mark_style('Single-Band Detection', True, size)),
               Line2D([], [], ls='', **mark_style(DUAL, False, size))]
    texts = ['Detected in both bands', 'Detected in one band', f'Detected, LR under {cutoff:g}']
    if quiet:
        handles.append(Line2D([], [], ls='', marker='o', ms=QUIET_PT, mec=OTHER, mfc=OTHER))
        texts.append('Phase center, nothing detected')
    return handles, texts


def place_labels(ax, labels, marks, taken):
    """Write each label beside its mark, on the side where it covers the
    fewest marks and earlier labels. ``labels`` = [(text, x, y, passes)],
    a shortlisted source's in bold and placed first; ``taken`` = the texts
    already on the map. Call once the axes are final."""
    scale = ax.figure.dpi / 72.0
    points = ax.transData.transform(np.array(marks))
    boxes = []
    for text in taken:
        box = text.get_window_extent()
        boxes.append((box.x0, box.y0, box.width, box.height))
    gap = 11
    for text, x, y, passes in sorted(labels, key=lambda label: not label[3]):
        size = 7.5 if passes else 6.5
        px, py = ax.transData.transform((x, y))
        w, h = 0.62 * size * len(text) * scale, 1.25 * size * scale
        best = None
        for dx, dy, anchor in ((gap, -0.4 * size, 'left'), (-gap, -0.4 * size, 'right'), (0, gap, 'center'), (0, -gap - size, 'center')):
            x0 = px + dx * scale
            if anchor == 'right':
                x0 -= w
            if anchor == 'center':
                x0 -= w / 2
            y0 = py + dy * scale
            hits = 0
            for mx, my in points:
                if x0 - 4 <= mx <= x0 + w + 4 and y0 - 4 <= my <= y0 + h + 4:
                    hits += 1
            for bx, by, bw, bh in boxes:
                if x0 < bx + bw and bx < x0 + w and y0 < by + bh and by < y0 + h:
                    hits += 3
            if best is None or hits < best[0]:
                best = (hits, dx, dy, anchor, x0, y0)
        ax.annotate(text, (x, y), xytext=(best[1], best[2]), textcoords='offset points', fontsize=size, ha=best[3],
                    va='bottom', fontweight='bold' if passes else None, color=INK if passes else '0.45')
        boxes.append((best[4], best[5], w, h))


def fermi_map(ax, panel, ratios, cutoff, circle_arcmin, sigma_per_95):
    """One Fermi source in arcmin from its position: the 95% and 1 sigma
    ellipses and the circle of each pointing, each named on the map, the
    selected sources left without a phase center, and every scheduled
    center. ``ratios`` = {field: the ratios of its scored sources}; a found
    center is blue where one of them reaches the cutoff. Returns what the
    map holds beyond the legend's fixed entries: 'no image', 'missed'."""
    from matplotlib.patches import Ellipse, Circle
    ax.grid(False)
    reach = 0.5
    taken = []
    if panel['conf95'] is not None:
        major, minor, pa = panel['conf95'][0] * 60, panel['conf95'][1] * 60, panel['conf95'][2]
        reach = max(reach, major)
        ax.add_patch(Ellipse((0, 0), 2 * major, 2 * minor, angle=90 - pa, fc=SHORTLISTED, alpha=0.08, ec='none'))
        turn = np.radians(np.arange(0, 360, 0.5))
        cos, sin = np.cos(np.radians(90 - pa)), np.sin(np.radians(90 - pa))
        for scale, lw, name in ((1.0, 1.3, '95%'), (1 / sigma_per_95, 0.9, '1σ')):
            ax.add_patch(Ellipse((0, 0), 2 * major * scale, 2 * minor * scale, angle=90 - pa, fill=False, ec=INK, lw=lw))
            # each ellipse is named under its lowest point
            north = scale * (major * np.cos(turn) * sin + minor * np.sin(turn) * cos)
            east = scale * (major * np.cos(turn) * cos - minor * np.sin(turn) * sin)
            low = int(np.argmin(north))
            taken.append(ax.annotate(name, (east[low], north[low]), xytext=(0, -2), textcoords='offset points',
                                     fontsize=7, ha='center', va='top'))
    numbers = {}
    for center in panel['centers']:
        numbers.setdefault(center['pointing'], pointing_number(center['name']))
    for name, ra, dec in panel['pointings']:
        east, north = project(ra, dec, panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        ax.add_patch(Circle((east, north), circle_arcmin, fill=False, ec='0.55', lw=1.0, ls='--'))
        taken.append(ax.text(east, north + circle_arcmin - 0.15, f'{numbers.get(name) or name} field of view',
                             fontsize=6.5, color='0.4', ha='center', va='top'))
        reach = max(reach, abs(east) + circle_arcmin, abs(north) + circle_arcmin)
    ax.plot(0, 0, '+', color=INK, ms=9, mew=1.2, zorder=3)
    extra = set()
    labels, marks = [], []
    for missed in panel['missed']:
        if missed['beside']:          # a center stands beside it: that center is on the map
            continue
        east, north = project(missed['ra'], missed['dec'], panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        ax.plot(east, north, 'x', color=INK, ms=7, mew=1.6, zorder=4)
        marks.append((east, north))
        reach = max(reach, abs(east), abs(north))
        extra.add('missed')
    one_pointing = len(set(numbers.values())) == 1 and '' not in numbers.values()
    for center in panel['centers']:
        east, north = project(center['ra'], center['dec'], panel['ra'], panel['dec'])
        east, north = float(east) * 60, float(north) * 60
        marks.append((east, north))
        name = center['name']
        short = name[len(pointing_number(name)) + 1:] if one_pointing else name
        if center['class'] in FOUND:
            scored = ratios.get(name, [])
            passes = bool(scored) and max(scored) >= cutoff
            ax.plot(east, north, ls='', zorder=6 if passes else 5, **mark_style(center['class'], passes))
            text = name if passes else short
            if scored:
                text += '   LR ' + ', '.join(f'{lr:.2f}' for lr in scored)
            labels.append((text, east, north, passes))
        else:
            empty = not center['on_disk'] or center['class'] == NO_DATA
            ax.plot(east, north, 'o', ms=QUIET_PT, mec=OTHER, mfc='white' if empty else OTHER, zorder=4)
            if empty:
                extra.add('no image')
            labels.append((short, east, north, False))
    reach *= 1.08
    ax.set_xlim(reach, -reach)        # east to the left
    ax.set_ylim(-reach, reach)
    ax.set_aspect('equal')
    ax.tick_params(labelsize=7)
    ax.set_xlabel('arcmin east of the Fermi position', fontsize=8)
    ax.set_ylabel('arcmin north', fontsize=8)
    return extra, labels, marks, taken


def map_legend(ax, cutoff, extra):
    """The legend beside a map: its fixed entries, then the two rare marks
    where this map has them"""
    from matplotlib.lines import Line2D
    handles, texts = legend_handles(cutoff)
    if 'no image' in extra:
        handles.append(Line2D([], [], ls='', marker='o', ms=QUIET_PT, mec=OTHER, mfc='white'))
        texts.append('Phase center, no image')
    if 'missed' in extra:
        handles.append(Line2D([], [], ls='', marker='x', ms=7, mec=INK, mew=1.6))
        texts.append('Selected source with no phase center')
    ax.legend(handles, texts, loc='upper left', bbox_to_anchor=(1.06, 1.02), frameon=False, fontsize=8,
              labelspacing=1.0, handlelength=1.6)


def uv_square(ax, points):
    """The uv coverage of a source, a color per band, both halves of the
    plane, to the same limits on every page. ``points`` = {subband: (u, v)}
    in megawavelengths; a band with none is not drawn."""
    from matplotlib.patches import Circle
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    for ring in UV_RINGS:
        ax.add_patch(Circle((0, 0), ring, fill=False, ec='0.8', lw=0.5))
        ax.text(0, -ring, f'{ring} Mλ', fontsize=5.5, color='0.5', ha='center', va='bottom')
    for band in ('upper', 'lower'):       # the lower band's points lie inside the upper's, so they go on top
        if band in points:
            u, v = points[band]
            ax.plot(np.r_[u, -u], np.r_[v, -v], '.', ms=1.8, mew=0, color=BANDS[band], alpha=0.7, rasterized=True)
    ax.set_xlim(UV_LIMIT, -UV_LIMIT)      # east to the left, as the image
    ax.set_ylim(-UV_LIMIT, UV_LIMIT)
    ax.set_aspect('equal')
    label = 'uv coverage' if points else 'uv coverage: no uv file or split on disk'
    ax.text(0.04, 0.96, label, transform=ax.transAxes, fontsize=6.5, color='0.35', va='top')


def source_row(fig, top, item):
    """One source: its joint image, its uv coverage and its numbers, three
    squares side by side. ``item`` = {'row': its line of the shortlist,
    'sheet': its block as ``detections_sheet`` takes one, 'uv': {subband:
    (u, v)}}."""
    row, sheet = item['row'], item['sheet']
    band = dict(sheet['bands'][0], label='')          # the joint image; its sigma stands beside the ratio
    detection_panel(axes_at(fig, MARGIN_IN, top, SQUARE_IN, SQUARE_IN), sheet, band)
    uv_square(axes_at(fig, MARGIN_IN + SQUARE_IN, top, SQUARE_IN, SQUARE_IN), item['uv'])
    x = MARGIN_IN + 2 * SQUARE_IN + PAD_IN
    text_at(fig, x, top + PAD_IN, row['field'], fontsize=11, fontweight='bold')
    text_at(fig, x + 0.9, top + PAD_IN + 0.03, f"{row['class'].replace(' Detection', '')}  ·  {row['session']}", fontsize=8)
    ratio = f"LR {row['lr']:.2f}"
    text_at(fig, x, top + 0.36, ratio, fontsize=12, fontweight='bold')
    snr = number(row['joint_snr'])
    if snr is not None:
        text_at(fig, x + 0.22 + 0.095 * len(ratio), top + 0.415, f'({snr:.1f}σ joint image)', fontsize=7, color='0.35')
    # the small lines stand on the bottom of the square, and the numbers share what is left
    small = []
    if row['note']:
        small.append(note_line(row['note']))
    small.append(f"LR = {row['position_term']:.3g} / {row['expected_chance']:.3g}")
    small.append(f"Schinzel et al. 2017: {row['lr_disk']:.2f}")
    text_at(fig, x, top + SQUARE_IN - PAD_IN, '\n'.join(small), fontsize=6.5, color='0.35', va='bottom', linespacing=1.4)
    lines = number_lines(row)
    first = top + 0.74
    step = min(0.185, (top + SQUARE_IN - PAD_IN - 0.13 * len(small) - 0.03 - first) / len(lines))
    for k, (label, value, kind) in enumerate(lines):
        y = first + k * step
        if kind == 'mono':
            text_at(fig, x, y, label, fontsize=7, color='0.35')
            text_at(fig, x + 0.98, y, value, fontsize=6.8, family=MONO)
        elif kind in BANDS:
            text_at(fig, x, y, label, fontsize=7, color=BANDS[kind], fontweight='bold')
            text_at(fig, x + 1.03, y, value, fontsize=7)
        else:
            text_at(fig, x, y, label, fontsize=7, color='0.35')
            text_at(fig, x + 1.03, y, value, fontsize=7)


def fermi_pages(pdf, plt, entry, cutoff, circle_arcmin, sigma_per_95, page, pages):
    """The pages of one Fermi source: the map with its first sources under
    it, then pages of sources alone. ``entry`` = {'panel', 'items' (the
    sources that passed, best first), 'ratios' ({field: the ratios of its
    scored sources})}. Returns the number of the next page."""
    panel, items = entry['panel'], entry['items']
    fig = plt.figure(figsize=PAGE_IN)
    text_at(fig, MARGIN_IN, 0.45, panel['name'], fontsize=15, fontweight='bold')
    scored = 0
    for ratios in entry['ratios'].values():
        scored += len(ratios)
    line = f"{len(items)} source{'s' if len(items) != 1 else ''} on the shortlist (LR {cutoff:g} or more)"
    if scored > len(items):
        line += f', {scored - len(items)} more detected below it'
    numbers = {}
    for center in panel['centers']:
        numbers.setdefault(center['pointing'], pointing_number(center['name']))
    aims = []
    for pointing in panel['pointings']:
        aims.append(f'{numbers[pointing[0]]} ({pointing[0]})' if numbers.get(pointing[0]) else pointing[0])
    if aims:
        line += f";  pointing{'s' if len(aims) > 1 else ''} {', '.join(aims)}"
    text_at(fig, MARGIN_IN, 0.8, line, fontsize=9)
    ax = axes_at(fig, MARGIN_IN + 0.4, 1.2, MAP_IN, MAP_IN)
    extra, labels, marks, taken = fermi_map(ax, panel, entry['ratios'], cutoff, circle_arcmin, sigma_per_95)
    map_legend(ax, cutoff, extra)
    top = 1.2 + MAP_IN + 0.65
    for item in items[:ROWS_WITH_MAP]:
        source_row(fig, top, item)
        top += SQUARE_IN
    page_number(fig, page, pages)
    fig.canvas.draw()                 # the map takes its final shape before the names are placed
    place_labels(ax, labels, marks, taken)
    pdf.savefig(fig)
    plt.close(fig)
    page += 1
    rest = items[ROWS_WITH_MAP:]
    while rest:
        fig = plt.figure(figsize=PAGE_IN)
        text_at(fig, MARGIN_IN, 0.45, f"{panel['name']}, continued", fontsize=15, fontweight='bold')
        top = 1.0
        for item in rest[:ROWS_PER_PAGE]:
            source_row(fig, top, item)
            top += SQUARE_IN
        page_number(fig, page, pages)
        pdf.savefig(fig)
        plt.close(fig)
        page += 1
        rest = rest[ROWS_PER_PAGE:]
    return page


def table_lines(fig, top, columns, lines, bold_last=False):
    """A table in the monospace font: ``columns`` = [(inches from the
    margin, heading, side)], ``lines`` = one list of values per line. With
    ``bold_last`` the last line is a total, bold under a rule. Returns the
    top of what follows."""
    from matplotlib.lines import Line2D
    for x, heading, side in columns:
        text_at(fig, MARGIN_IN + x, top, heading, fontsize=7.5, fontweight='bold', ha=side, family=MONO)
    y = top + LINE_IN * 1.2
    for k, values in enumerate(lines):
        total = bold_last and k == len(lines) - 1
        if total:
            y += 0.05
            right = max(x for x, heading, side in columns)
            fig.add_artist(Line2D([MARGIN_IN / PAGE_IN[0], (MARGIN_IN + right) / PAGE_IN[0]],
                                  [1 - (y - 0.03) / PAGE_IN[1]] * 2, color='0.5', lw=0.5))
        for (x, heading, side), value in zip(columns, values):
            text_at(fig, MARGIN_IN + x, y, str(value), fontsize=7.5, ha=side, family=MONO,
                    fontweight='bold' if total else None)
        y += LINE_IN
    return y


SESSION_COLUMNS = [(0.0, 'session', 'left'), (1.9, 'Fermi fields', 'right'), (3.2, 'phase centers', 'right'),
                   (4.5, 'sources found', 'right')]
LIST_COLUMNS = [(0.0, '', 'left'), (0.35, 'Fermi source', 'left'), (2.2, 'field', 'left'), (3.4, 'class', 'left'),
                (5.25, 'session', 'left'), (6.55, 'LR', 'right'), (7.25, 'page', 'right')]


def list_lines(fig, top, listed, first):
    """Lines of the shortlist: a running number, Fermi source, field, class,
    session, ratio and the page of its Fermi source"""
    lines = []
    for k, (row, page) in enumerate(listed):
        lines.append([first + k, row['fermi'], row['field'], row['class'], row['session'], f"{row['lr']:.2f}", page])
    table_lines(fig, top, LIST_COLUMNS, lines)


def session_lines(sessions, fermi_total=None):
    """The sessions' table: a line each, then their total. A Fermi source
    two sessions pointed at counts once in ``fermi_total``, the total of
    its column where given."""
    lines = []
    total = ['total', 0, 0, 0, 0]
    for session in sessions:
        values = [session['code'], session['fermi'], session['fields'], session['found'], session['passing']]
        lines.append(values)
        for k in (1, 2, 3, 4):
            total[k] += values[k]
    if fermi_total is not None:
        total[1] = fermi_total
    lines.append(total)
    return lines


def list_room(sessions):
    """How many lines of the list go under the overview's panel: what fits
    above the page number, or none when that is fewer than LIST_LEAST and
    the list starts on a page of its own"""
    top = 0.95 + LINE_IN * (len(sessions) + 2.2) + 0.05 + 0.45 + PANEL_IN[1] + 0.75
    fit = int((PAGE_IN[1] - 0.65 - top) / LINE_IN - 1.2)
    if fit < LIST_LEAST:
        return 0
    return fit


def shortlist_pdf(out, cutoff, sessions, points, entries, circle_arcmin, sigma_per_95, fermi_total=None):
    """Write the shortlist PDF. ``sessions`` = [{'code', 'fermi', 'fields',
    'found', 'passing'}], ``fermi_total`` = the Fermi sources they pointed
    at between them, ``points`` = [(row, center)] for every scored source,
    ``entries`` = one per Fermi source with a source that passed, in the
    order of their pages, as ``fermi_pages`` takes them. The list follows
    the same order."""
    plt = mpl()
    from matplotlib.backends.backend_pdf import PdfPages
    passing = []
    for entry in entries:
        for item in entry['items']:
            passing.append(item['row'])
    # the list runs over as many pages as it needs, and the Fermi sources follow it
    list_first = list_room(sessions)
    list_pages = 1
    if len(passing) > list_first:
        list_pages += int(np.ceil((len(passing) - list_first) / LIST_MORE))
    page_of = {}
    page = list_pages + 1
    for entry in entries:
        page_of[entry['panel']['name']] = page
        page += 1
        if len(entry['items']) > ROWS_WITH_MAP:
            page += int(np.ceil((len(entry['items']) - ROWS_WITH_MAP) / ROWS_PER_PAGE))
    pages = page - 1
    listed = []
    for row in passing:
        listed.append((row, page_of[row['fermi']]))

    with PdfPages(out, metadata={'Title': f'Fermi associations at LR {cutoff:g} or more', 'Creator': 'brightpipe'}) as pdf:
        fig = plt.figure(figsize=PAGE_IN)
        text_at(fig, MARGIN_IN, 0.45, f'Fermi associations at LR {cutoff:g} or more', fontsize=15, fontweight='bold')
        columns = SESSION_COLUMNS + [(5.9, f'at LR {cutoff:g} or more', 'right')]
        top = table_lines(fig, 0.95, columns, session_lines(sessions, fermi_total), bold_last=True)
        unscored = sum(session['found'] - session.get('scored', session['found']) for session in sessions)
        if unscored:
            text_at(fig, MARGIN_IN, top, f'{unscored} of the sources found could not be scored: '
                    'their Fermi source has no ellipse', fontsize=7.5)
        top += 0.45
        ax = axes_at(fig, MARGIN_IN + 0.55, top, PANEL_IN[0], PANEL_IN[1])
        names, marks = [], []
        crowded = len(passing) > NAMED_MOST
        if points:
            names, marks, pushes = terms_panel(ax, points, cutoff=cutoff, label_pt=8, tick_pt=7, crowded=crowded,
                                               mark=panel_mark)
        note = ('LR = position term / chance sources.\n\nUp is closer to the Fermi position,\n'
                'left is a brighter and so rarer\nsource.')
        if crowded:
            note += '\n\nThe list has the names.'
        text_at(fig, MARGIN_IN + 5.45, top + 0.05, note, fontsize=7.5, linespacing=1.45)
        handles, texts = legend_handles(cutoff, PANEL_PT, quiet=False)
        ax.legend(handles, texts, loc='upper left', bbox_to_anchor=(1.05, 0.64), frameon=False, fontsize=8,
                  labelspacing=1.0, handlelength=1.6)
        top += PANEL_IN[1] + 0.75
        if list_first:
            list_lines(fig, top, listed[:list_first], 1)
        page_number(fig, 1, pages)
        fig.canvas.draw()             # the panel takes its final shape before the names are placed
        if names:
            labels = [(name, x, y, True) for name, x, y in names]
            place_labels(ax, labels, marks, [])
        pdf.savefig(fig)
        plt.close(fig)
        page = 2
        rest = listed[list_first:]
        first = list_first + 1
        while rest:
            fig = plt.figure(figsize=PAGE_IN)
            text_at(fig, MARGIN_IN, 0.45, f'Fermi associations at LR {cutoff:g} or more, continued', fontsize=15,
                    fontweight='bold')
            list_lines(fig, 1.0, rest[:LIST_MORE], first)
            page_number(fig, page, pages)
            pdf.savefig(fig)
            plt.close(fig)
            page += 1
            first += LIST_MORE
            rest = rest[LIST_MORE:]
        for entry in entries:
            page = fermi_pages(pdf, plt, entry, cutoff, circle_arcmin, sigma_per_95, page, pages)
    return out
