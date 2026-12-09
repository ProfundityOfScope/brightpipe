"""The shortlist PDF: an overview of every scored source against the cutoff,
then a page per Fermi source with a map of its ellipse and phase centers over
the subband images of each of its sources that passed."""

import numpy as np

from .style import mpl
from .images import detection_panel, place_names
from .sky import fermi_panel, terms_panel, panel_names, class_rings, crowd_style, project
from .sky import INK, AIM, INSIDE, OUTSIDE, MISSED
from ..classes import FOUND

PAGE_IN = (8.5, 11.0)     # every page, inches
MARGIN_IN = 0.6
MAP_IN = 3.7              # side of the map on a Fermi source's page
IMAGE_IN = 1.85           # side of a subband image
ROW_IN = 2.5              # a source's row: its band lines, its images and the gap under them
ROWS_WITH_MAP = 2         # sources under the map; more go on pages of ROWS_PER_PAGE
ROWS_PER_PAGE = 3
LIST_FIRST = 18           # lines of the list on the overview page, and on each page after it
LIST_MORE = 50
LINE_IN = 0.17            # one line of the list
NAMED_MOST = 20           # with more sources at the cutoff than this, the overview drops their names and rings
BACKGROUND_NOTE = ('Background: counts of compact sources fitted between 0.18 and 5 Jy at 8 GHz '
                   '(Schinzel et al. 2017) and extrapolated to these fluxes.')
IMAGE_NOTE = 'On an image: cyan ring, the peak counted in the band; green, the match ellipse; white, the beam.'


def axes_at(fig, left, top, width, height):
    """Axes placed in inches from the top left of the page"""
    return fig.add_axes([left / PAGE_IN[0], 1 - (top + height) / PAGE_IN[1], width / PAGE_IN[0], height / PAGE_IN[1]])


def text_at(fig, left, top, text, **style):
    """Text with its top at ``top`` inches from the top of the page"""
    style.setdefault('va', 'top')
    return fig.text(left / PAGE_IN[0], 1 - top / PAGE_IN[1], text, **style)


def footer(fig, note, page, pages):
    text_at(fig, MARGIN_IN, PAGE_IN[1] - 0.5, note, fontsize=6.5, color='0.35', linespacing=1.4)
    text_at(fig, PAGE_IN[0] - MARGIN_IN, PAGE_IN[1] - 0.5, f'{page} / {pages}', fontsize=7, color='0.35', ha='right')


def number(value):
    """A table value as a float; None where the table is blank"""
    if value is None or value == '':
        return None
    return float(value)


def sexagesimal(ra, dec):
    """'17:30:59.1600 -11:21:57.240' from degrees"""
    seconds = round(ra / 15.0 * 3600, 4)
    h = int(seconds // 3600)
    m = int((seconds - 3600 * h) // 60)
    s = seconds - 3600 * h - 60 * m
    arcsec = round(abs(dec) * 3600, 3)
    d = int(arcsec // 3600)
    am = int((arcsec - 3600 * d) // 60)
    asec = arcsec - 3600 * d - 60 * am
    sign = '-' if dec < 0 else '+'
    return f'{h:02d}:{m:02d}:{s:07.4f} {sign}{d:02d}:{am:02d}:{asec:06.3f}'


def flux_text(row, band):
    """A band's flux as the catalog has it: a value, a limit, or nothing"""
    flux, err = number(row[f'{band}_flux']), number(row[f'{band}_flux_err'])
    if flux is None:
        return f'{band}: no flux'
    if err is None:
        return f'{band}: {flux * 1e3:.2f} mJy'
    if err < 0:
        return f'{band}: under {flux * 1e3:.2f} mJy'
    return f'{band}: {flux * 1e3:.2f} ± {err * 1e3:.2f} mJy'


def index_text(row):
    alpha, err = number(row['alpha']), number(row['alpha_err'])
    if alpha is None:
        return 'spectral index: none, one band has no flux'
    if row['alpha_note'] == '<':
        return f'spectral index: at most {alpha:.2f}'
    if row['alpha_note'] == '>':
        return f'spectral index: at least {alpha:.2f}'
    return f'spectral index: {alpha:.2f} ± {err:.2f}'


def source_name(row):
    """A source's field, with its number when it is the field's second"""
    if int(row['source']) > 1:
        return f"{row['field']} ({row['source']})"
    return row['field']


def source_row(fig, top, item):
    """One source: its subband images side by side, its numbers beside them.
    ``item`` = {'row': its line of the shortlist, 'sheet': its block as
    ``detections_sheet`` takes one}."""
    row, sheet = item['row'], item['sheet']
    for j, band in enumerate(sheet['bands']):
        ax = axes_at(fig, MARGIN_IN + j * IMAGE_IN, top + 0.4, IMAGE_IN, IMAGE_IN)
        detection_panel(ax, sheet, band)
    x = MARGIN_IN + len(sheet['bands']) * IMAGE_IN + 0.35
    y = top + 0.4
    text_at(fig, x, y, source_name(row), fontsize=11, fontweight='bold')
    text_at(fig, x, y + 0.23, f"{row['class']}, {row['session']}", fontsize=8.5)
    y += 0.21
    lines = []
    ra, dec = number(row['ra']), number(row['dec'])
    if ra is not None:
        err = number(row['pos_err_mas'])
        place = f'ICRS {sexagesimal(ra, dec)}'
        if err is not None:
            place += f', ± {err:.1f} mas'
        lines.append(place)
    lines.append(f"{flux_text(row, 'lower')};  {flux_text(row, 'upper')}")
    lines.append(index_text(row))
    lines.append(f"{row['sep_arcmin']:.2f} arcmin from the Fermi position: n = {row['n']:.2f} position errors")
    lines.append(f"position term {row['position_term']:.3g};  "
                 f"{row['expected_chance']:.3g} sources expected by chance")
    text_at(fig, x, y + 0.27, '\n'.join(lines), fontsize=7.5, linespacing=1.5)
    y += 0.27 + 0.165 * len(lines) + 0.06
    text_at(fig, x, y, f"LR = {row['position_term']:.3g} / {row['expected_chance']:.3g} = {row['lr']:.2f}",
            fontsize=10, fontweight='bold')
    text_at(fig, x, y + 0.22, f"older approach (Schinzel et al. 2017): {row['lr_disk']:.2f}", fontsize=7.5, color='0.35')
    if row['note']:
        text_at(fig, x, y + 0.4, row['note'], fontsize=7, color='0.35')


def map_legend(ax, panel, cutoff):
    """The legend beside a map, with only the marks this map has"""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=INK, lw=1.3, label='Fermi 95% ellipse'),
               Line2D([], [], color=INK, lw=0.9, ls='-.', label='1 sigma ellipse'),
               Line2D([], [], color=AIM, lw=1.0, ls='--', label='Pointing FoV')]
    inside, outside, half, hollow, far, beside = False, False, False, False, False, False
    for center in panel['centers']:
        if center['inside']:
            inside = True
        else:
            outside = True
        if not center['on_disk']:
            hollow = True
        elif center['class'] == 'no data':
            half = True
    for missed in panel['missed']:
        if missed['beside']:
            beside = True
        else:
            far = True
    if inside:
        handles.append(Line2D([], [], ls='', marker='o', ms=8, mec=INSIDE, mfc=INSIDE, label='phase center inside the ellipse'))
    if outside:
        handles.append(Line2D([], [], ls='', marker='s', ms=8, mec=OUTSIDE, mfc=OUTSIDE,
                              label='phase center outside the ellipse'))
    if half:
        handles.append(Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='0.3', mew=1.6, fillstyle='left',
                              markerfacecoloralt='white', label='half: in the data, no image'))
    if hollow:
        handles.append(Line2D([], [], ls='', marker='o', ms=8, mec='0.3', mfc='white', mew=1.6,
                              label='hollow: not in the data'))
    if far:
        handles.append(Line2D([], [], ls='', marker='x', ms=8, mec=MISSED, mew=2.0,
                              label='selected source with no phase center'))
    if beside:
        handles.append(Line2D([], [], ls='', marker='D', ms=11, mec=MISSED, mfc='none', mew=1.6,
                              label='took the place of a selected\nsource beside it'))
    texts = []
    for handle in handles:
        texts.append(handle.get_label())
    for kind in FOUND:
        for center in panel['centers']:
            if center['class'] == kind:
                handles.append(class_rings(ax, [], [], kind))
                texts.append(kind)
                break
    handles.append(Line2D([], [], color=AIM, lw=0.8, label=''))
    texts.append(f'to a source at LR {cutoff:g} or more')
    ax.legend(handles, texts, loc='upper left', bbox_to_anchor=(1.06, 1.02), frameon=False, fontsize=7.5,
              labelspacing=1.1, handlelength=2.2)


def terms_legend(ax, crowded):
    """The legend beside the overview's panel: where a source lies, and how
    its class is drawn, by rings or, where those would crowd, by the fill"""
    from matplotlib.lines import Line2D
    size = 6 if crowded else 8
    handles = [Line2D([], [], ls='', marker='o', ms=size, mec=INSIDE, mfc=INSIDE),
               Line2D([], [], ls='', marker='s', ms=size, mec=OUTSIDE, mfc=OUTSIDE),
               Line2D([], [], ls='', marker='o', ms=4, mec='0.72', mfc='0.72')]
    texts = ['inside its Fermi 95% ellipse', 'outside it', 'under the cutoff']
    gray = {'inside': True}
    for kind in FOUND:
        if crowded:
            style = crowd_style(gray, kind)
            style['mec'] = '0.3'
            if style['mfc'] != 'white':
                style['mfc'] = '0.3'
            handles.append(Line2D([], [], ls='', **style))
        else:
            handles.append(class_rings(ax, [], [], kind))
        texts.append(kind)
    ax.legend(handles, texts, loc='upper left', bbox_to_anchor=(1.05, 0.64), frameon=False, fontsize=7.5,
              labelspacing=1.1, handlelength=2.2)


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
    title_line = panel_names(panel)[0]
    text_at(fig, MARGIN_IN, 0.8, f"{len(items)} of its {scored} scored source{'s' if scored != 1 else ''} "
            f"at LR {cutoff:g} or more;  {title_line}", fontsize=9)
    ax = axes_at(fig, MARGIN_IN + 0.4, 1.2, MAP_IN, MAP_IN)
    labels = {}
    for center in panel['centers']:
        name = center['name']
        labels[name] = name
        if name in entry['ratios']:
            ratios = ', '.join(f'{lr:.2f}' for lr in entry['ratios'][name])
            labels[name] = f'{name}: LR {ratios}'
    names, marks, pushes = fermi_panel(ax, panel, circle_arcmin, labels, sigma_per_95)
    for item in items:
        for center in panel['centers']:
            if center['name'] == item['row']['field']:
                east, north = project(center['ra'], center['dec'], panel['ra'], panel['dec'])
                ax.plot([0, float(east) * 60], [0, float(north) * 60], color=AIM, lw=0.8, zorder=2)
    ax.plot(0, 0, '+', color=INK, ms=9, mew=1.2, zorder=3)
    ax.tick_params(labelsize=7)
    ax.set_xlabel('arcmin east of the Fermi position', fontsize=8)
    ax.set_ylabel('arcmin north', fontsize=8)
    map_legend(ax, panel, cutoff)
    top = 1.2 + MAP_IN + 0.55
    for item in items[:ROWS_WITH_MAP]:
        source_row(fig, top, item)
        top += ROW_IN
    footer(fig, IMAGE_NOTE, page, pages)
    fig.canvas.draw()                 # the map takes its final shape before the names are placed
    place_names(ax, names, marks, size=7, push=pushes)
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
            top += ROW_IN
        footer(fig, IMAGE_NOTE, page, pages)
        pdf.savefig(fig)
        plt.close(fig)
        page += 1
        rest = rest[ROWS_PER_PAGE:]
    return page


LIST_COLUMNS = [(0.0, '', 'left'), (0.35, 'Fermi source', 'left'), (2.2, 'field', 'left'), (3.4, 'class', 'left'),
                (5.25, 'session', 'left'), (6.55, 'LR', 'right'), (7.25, 'page', 'right')]


def list_lines(fig, top, listed, first):
    """Lines of the shortlist under a heading: rank, Fermi source, field,
    class, session, ratio and the page of its Fermi source"""
    for x, heading, side in LIST_COLUMNS:
        text_at(fig, MARGIN_IN + x, top, heading, fontsize=8, fontweight='bold', ha=side)
    for k, (row, page) in enumerate(listed):
        y = top + LINE_IN * (k + 1.2)
        values = [str(first + k), row['fermi'], source_name(row), row['class'], row['session'], f"{row['lr']:.2f}", str(page)]
        for (x, heading, side), value in zip(LIST_COLUMNS, values):
            text_at(fig, MARGIN_IN + x, y, value, fontsize=8, ha=side)


def shortlist_pdf(out, cutoff, sessions, points, entries, circle_arcmin, sigma_per_95):
    """Write the shortlist PDF. ``sessions`` = [{'code', 'fields', 'found',
    'scored', 'passing'}], ``points`` = [(row, center)] for every scored
    source, ``entries`` = one per Fermi source with a source that passed,
    best first, as ``fermi_pages`` takes them."""
    plt = mpl()
    from matplotlib.backends.backend_pdf import PdfPages
    passing = []
    for entry in entries:
        for item in entry['items']:
            passing.append(item['row'])
    passing.sort(key=lambda row: -row['lr'])
    # the list runs over as many pages as it needs, and the Fermi sources follow it
    list_pages = 1
    if len(passing) > LIST_FIRST:
        list_pages += int(np.ceil((len(passing) - LIST_FIRST) / LIST_MORE))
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
        columns = [(0.0, 'session', 'left'), (2.2, 'science fields', 'right'), (3.5, 'sources found', 'right'),
                   (4.5, 'scored', 'right'), (6.1, f'at LR {cutoff:g} or more', 'right')]
        top = 0.95
        for x, heading, side in columns:
            text_at(fig, MARGIN_IN + x, top, heading, fontsize=8, fontweight='bold', ha=side)
        for k, session in enumerate(sessions):
            values = [session['code'], session['fields'], session['found'], session['scored'], session['passing']]
            for (x, heading, side), value in zip(columns, values):
                text_at(fig, MARGIN_IN + x, top + LINE_IN * (k + 1.2), str(value), fontsize=8, ha=side)
        top += LINE_IN * (len(sessions) + 1.2) + 0.45
        ax = axes_at(fig, MARGIN_IN + 0.55, top, 4.6, 3.9)
        names, marks, pushes = [], [], []
        crowded = len(passing) > NAMED_MOST
        if points:
            names, marks, pushes = terms_panel(ax, points, cutoff=cutoff, label_pt=8, tick_pt=7, crowded=crowded)
        note = ('LR = position term / chance sources.\n\nUp is closer to the Fermi position,\n'
                'left is a brighter and so rarer\nsource.')
        if crowded:
            note += '\n\nThe list has the names.'
        text_at(fig, MARGIN_IN + 5.45, top + 0.05, note, fontsize=7.5, linespacing=1.45)
        terms_legend(ax, crowded)
        top += 3.9 + 0.75
        list_lines(fig, top, listed[:LIST_FIRST], 1)
        footer(fig, BACKGROUND_NOTE, 1, pages)
        fig.canvas.draw()             # the panel takes its final shape before the names are placed
        if names:
            place_names(ax, names, marks, size=7, push=pushes)
        pdf.savefig(fig)
        plt.close(fig)
        page = 2
        rest = listed[LIST_FIRST:]
        first = LIST_FIRST + 1
        while rest:
            fig = plt.figure(figsize=PAGE_IN)
            text_at(fig, MARGIN_IN, 0.45, f'Fermi associations at LR {cutoff:g} or more, continued', fontsize=15,
                    fontweight='bold')
            list_lines(fig, 1.0, rest[:LIST_MORE], first)
            footer(fig, BACKGROUND_NOTE, page, pages)
            pdf.savefig(fig)
            plt.close(fig)
            page += 1
            first += LIST_MORE
            rest = rest[LIST_MORE:]
        for entry in entries:
            page = fermi_pages(pdf, plt, entry, cutoff, circle_arcmin, sigma_per_95, page, pages)
    return out
