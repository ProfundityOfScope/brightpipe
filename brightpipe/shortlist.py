"""
The shortlist of Fermi associations over several sessions. The rollup
writes it into its folder when it is given a cutoff:

    python -m brightpipe.rollup --lr <cutoff>

This module has no command of its own; it holds what the rollup needs to
read the sessions, score them and draw the pages.

Every detection, in every session, is scored
against the Fermi catalog as the ``association`` step scores it; those whose
likelihood ratio reaches the cutoff make the shortlist. The cutoff has to be
given: none is built in. Written:

    shortlist.fits         the sources at the cutoff or above
    shortlist.pdf          an overview, then a page per Fermi source: a map of
                           its ellipse and phase centers, and under it the
                           joint image and the uv coverage of each of its
                           sources that passed

The table, the list in the PDF and its pages are ordered by Fermi source
name, which runs with right ascension; the sources of one Fermi source
follow each other by ratio, highest first.

The table is a FITS binary table. Each column has its unit and a line
on what it holds, and the header names the code, the sessions read, the
cutoff and the Fermi catalog.

Several sources of one Fermi source can pass, and all are kept:
``rank_in_fermi`` orders them. A place on the sky counts once, whether it was
imaged in two sessions or under two field names: the row of the session
and field that did best there stays (mark_repeats), the others name that one in
``repeat_of`` and do not pass. The cutoff is on ``lr``; ``lr_disk`` is only
shown.

Each session needs its catalog/ from a completed catalog step, state.json,
reports/splits.json, images/ and the key file in input/. The uv coverage
comes from the points imaging saves in images/, or from splits/ where a
session was imaged before it saved them. Runs under CASA's
Python, like the pipeline.
"""

import os
import json

from . import association, catalog_columns, layout, plots, schedule, tables
from .classes import FOUND, better
from .context import PipelineContext

# what a row takes from the session's catalog_fields.ecsv, and from its score
FIELD_COLUMNS = ['pointing', 'vlass', 'off_axis_arcmin', 'ra', 'dec', 'found_in', 'joint_snr',
                 'lower_pb', 'lower_fit_flux', 'lower_snr', 'lower_fit_east_mas', 'lower_fit_north_mas',
                 'lower_flux', 'lower_flux_err', 'lower_is_limit',
                 'upper_pb', 'upper_fit_flux', 'upper_snr', 'upper_fit_east_mas', 'upper_fit_north_mas',
                 'upper_flux', 'upper_flux_err', 'upper_is_limit',
                 'alpha', 'alpha_err', 'alpha_note', 'note']
SCORE_COLUMNS = ['sep_arcmin', 'n', 'inside95', 'flux_mjy', 'flux_from', 'snr', 'position_term', 'area95_arcmin2',
                 'density_deg2', 'expected_chance', 'lr', 'lr_disk']
COLUMNS = (['fermi', 'session', 'field', 'class'] + FIELD_COLUMNS[:-1] + SCORE_COLUMNS
           + ['lr_cutoff', 'passes', 'rank_in_fermi', 'repeat_of', 'note'])
# the columns this adds to those of the session tables, described as tables.py has them
OWN_TABLE = [
    ('lr_cutoff', float, None, 'the likelihood ratio a source needs to be listed, as given on the command line; '
                               'blank when none was given'),
    ('passes', bool, None, 'lr is at lr_cutoff or above and the row is not a repeat: the rows of the shortlist; '
                           'false when no cutoff was given'),
    ('rank_in_fermi', int, None, 'place among the scored sources of its Fermi source by lr, 1 the highest; '
                                 'blank for a repeat and for a source without a ratio'),
    ('repeat_of', str, None, 'the session and field that keep this place on the sky, where it has more than one '
                             'row and the other did better (shortlist.strength); blank otherwise'),
]


REPEAT_ARCSEC = 1.0       # phase centers this close are one place on the sky (catalog.CLUSTER_ARCSEC inside a session)


def catalog_complete(session_dir):
    """True when the session's catalog step is marked complete and its table
    is there: a half-rerun session, or one left by a --fields run, is not read"""
    with open(os.path.join(session_dir, PipelineContext.STATE_FILE), encoding='utf-8') as f:
        text = f.read()
    if not text.strip():
        return False
    if not json.loads(text).get('status', {}).get('catalog'):
        return False
    return os.path.exists(os.path.join(session_dir, layout.CATALOG, 'catalog_fields.ecsv'))


def find_sessions(folder):
    """The session folders in ``folder``, by name: (those with a completed
    catalog, the names of those that have run but have none yet)"""
    ready, waiting = [], []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.exists(os.path.join(path, PipelineContext.STATE_FILE)):
            continue
        if catalog_complete(path):
            ready.append(path)
        else:
            waiting.append(name)
    return ready, waiting


LEFT_OUT = 'no completed catalog in the current format yet, left out (rerun it from catalog)'


def session_lines(read, left_out):
    """One line per session folder, by name: ``read`` = [(name, what was
    read of it)], ``left_out`` = the names of those without a catalog"""
    lines = list(read)
    for name in left_out:
        lines.append((name, LEFT_OUT))
    lines.sort()
    texts = []
    for name, text in lines:
        texts.append(f'{name}: {text}')
    return texts


def read_session(session_dir, fermi_path, selected_path):
    """One session: its scored sources joined to their catalog rows, its
    Fermi panels, its counts, its context for the images, and every row of
    its field catalog by field name"""
    name = os.path.basename(os.path.normpath(session_dir))
    if not os.path.exists(os.path.join(session_dir, PipelineContext.STATE_FILE)):
        raise FileNotFoundError(f'{name}: no {PipelineContext.STATE_FILE}, not a session directory')
    if not catalog_complete(session_dir):
        raise RuntimeError(f'{name}: its catalog step is not complete; finish the session with a run without --fields')
    ctx = PipelineContext.load(session_dir)
    code = ctx.session_name
    if ctx.detections is None:
        raise RuntimeError(f'{code}: no detections on record; rerun the session from imaging')
    for record in ctx.detections.values():
        if record is not None and 'fit' not in record:
            raise RuntimeError(f'{code}: imaged by an earlier version of brightpipe; rerun the session from imaging')
    fields_csv = os.path.join(session_dir, layout.CATALOG, 'catalog_fields.ecsv')
    by_field = {}
    found = 0
    for row in tables.read(fields_csv):
        by_field[row['field']] = row
        if row['class'] in FOUND:
            found += 1
    rows = []
    for scored in association.associate(fields_csv, fermi_path):
        field = by_field[scored['field']]
        row = {'fermi': scored['fermi'], 'session': code, 'field': scored['field'],
               'class': scored['class'], 'pc_ra': float(field['pc_ra']), 'pc_dec': float(field['pc_dec'])}
        for column in FIELD_COLUMNS:
            row[column] = field[column]
        for column in SCORE_COLUMNS:
            row[column] = scored[column]
        rows.append(row)
    key_path = schedule.find_key(os.path.join(session_dir, layout.INPUT))
    panels = association.selection_panels(key_path, fields_csv, fermi_path, selected_path)
    return {'code': code, 'ctx': ctx, 'rows': rows, 'panels': panels, 'fermi': len(panels),
            'fields': len(by_field), 'found': found, 'by_field': by_field}


def strength(row):
    """What decides which row of one place on the sky stays: a source before
    a field with nothing found, and before a center with no image. Two
    sources go by ``snr``, the higher SNR of their band fits; two fields
    with nothing found by the SNR of the joint image."""
    if row.get('snr') is not None:
        return (2, row['snr'])
    if row.get('joint_snr') is not None:
        return (1, row['joint_snr'])
    return (0, 0.0)


def mark_repeats(rows):
    """A place on the sky counts once, however many sessions and field names
    it was scheduled under. Phase centers within REPEAT_ARCSEC of each other
    are one place; the row of the session and field that did best there
    (strength) stays, and the others name that one in ``repeat_of``."""
    places = []          # [ra, dec, {(session, field): its strength}]
    place_of = []        # the place of each row
    for row in rows:
        mine = None
        for place in places:
            if schedule.separation_arcmin(row['pc_ra'], row['pc_dec'], place[0], place[1]) * 60 <= REPEAT_ARCSEC:
                mine = place
                break
        if mine is None:
            mine = [row['pc_ra'], row['pc_dec'], {}]
            places.append(mine)
        key = (row['session'], row['field'])
        mine[2][key] = max(mine[2].get(key, (0, 0.0)), strength(row))
        place_of.append(mine)
    for row, place in zip(rows, place_of):
        kept = None
        for key, best in place[2].items():      # the first seen wins a tie
            if kept is None or best > place[2][kept]:
                kept = key
        if kept == (row['session'], row['field']):
            row['repeat_of'] = ''
        else:
            row['repeat_of'] = f'{kept[0]} {kept[1]}'


def apply_cutoff(rows, cutoff):
    """Set ``passes`` and ``rank_in_fermi``: a source passes with a ratio at
    the cutoff or above, and none passes when ``cutoff`` is None; the rank
    orders the scored sources of one Fermi source by ratio, 1 the highest.
    A repeat does neither."""
    by_fermi = {}
    for row in rows:
        row['lr_cutoff'] = cutoff
        row['passes'] = False
        row['rank_in_fermi'] = None
        if row['repeat_of'] or row['lr'] is None:
            continue
        row['passes'] = cutoff is not None and row['lr'] >= cutoff
        by_fermi.setdefault(row['fermi'], []).append(row)
    for group in by_fermi.values():
        group.sort(key=lambda row: -row['lr'])
        for k, row in enumerate(group):
            row['rank_in_fermi'] = k + 1
    return by_fermi


def fermi_order(row):
    """Sort key of the tables: by Fermi source name, which runs with right
    ascension; within one Fermi source its ranked sources by rank, then
    the repeats and the sources without a ratio"""
    ranked = row['rank_in_fermi'] is not None
    return (row['fermi'], not ranked, row['rank_in_fermi'] or 0, -(row['lr'] or 0.0), row['session'], row['field'])


def did_better(new, old):
    """True when a session has more on a phase center than another has: the
    center in its data where the other's is not, or a better class"""
    if not new['on_disk']:
        return False
    if not old['on_disk']:
        return True
    return better(old['class'], new['class']) != old['class']


def merge_panels(sessions):
    """One panel per Fermi source over the sessions. A center scheduled in
    two sessions is drawn once, as the session that did better with it has
    it. A selected source is left without a center only where every session
    that aimed at the Fermi source left it so."""
    merged = {}
    for session in sessions:
        for panel in session['panels']:
            mine = merged.get(panel['name'])
            if mine is None:
                merged[panel['name']] = {'name': panel['name'], 'ra': panel['ra'], 'dec': panel['dec'],
                                         'conf95': panel['conf95'], 'pointings': list(panel['pointings']),
                                         'centers': list(panel['centers']), 'missed': list(panel['missed'])}
                continue
            known = [p[0] for p in mine['pointings']]
            for pointing in panel['pointings']:
                if pointing[0] not in known:
                    mine['pointings'].append(pointing)
            for center in panel['centers']:
                place = None
                for k, old in enumerate(mine['centers']):
                    if old['name'] == center['name']:
                        place = k
                if place is None:
                    mine['centers'].append(center)
                elif did_better(center, mine['centers'][place]):
                    mine['centers'][place] = center
            theirs = [(round(m['ra'], 6), round(m['dec'], 6)) for m in panel['missed']]
            still = []
            for missed in mine['missed']:
                if (round(missed['ra'], 6), round(missed['dec'], 6)) in theirs:
                    still.append(missed)
            mine['missed'] = still
    return merged


def add_scored(panels, rows, fermi_path):
    """The panels come by pointing and the scores by phase center, so a field
    can be scored against a Fermi source its pointing is not the nearest to.
    Such a field joins that source's panel, and the source gets a panel if it
    has none."""
    table = None
    for row in rows:
        panel = panels.get(row['fermi'])
        if panel is None:
            if table is None:
                from astropy.table import Table
                table = Table.read(fermi_path, hdu=1)
                names = [str(name).strip() for name in table['Source_Name']]
            i = names.index(row['fermi'])
            panel = {'name': row['fermi'], 'ra': float(table['RAJ2000'][i]), 'dec': float(table['DEJ2000'][i]),
                     'conf95': association.ellipse(table, i, 95), 'pointings': [], 'centers': [], 'missed': []}
            panels[row['fermi']] = panel
        name = schedule.normalize(row['field'])
        if name not in [center['name'] for center in panel['centers']]:
            panel['centers'].append({'name': name, 'pointing': row['pointing'], 'ra': row['pc_ra'], 'dec': row['pc_dec'],
                                     'vlass': row['vlass'], 'ellipse_dist': row['n'] / association.SIGMA_PER_95,
                                     'inside': row['inside95'], 'off_axis_arcmin': None, 'on_disk': True,
                                     'class': row['class']})


def center_of(panel, row):
    name = schedule.normalize(row['field'])
    for center in panel['centers']:
        if center['name'] == name:
            return center
    return None


def image_block(ctx, row):
    """A source's joint image, as the detections sheet draws it; one whose
    FITS is no longer on disk says so"""
    from .steps import catalog           # here: the step needs CASA's Python
    sheet = catalog.sheet_row(ctx, ctx.detections[row['field']], row['field'], row['class'])
    for band in sheet['bands']:
        if band.get('fits') and not os.path.exists(band['fits']):
            del band['fits']
            band['blank'] = 'image not on disk'
    return sheet


def uv_block(ctx, row):
    """A source's uv coverage for its page, {subband: (u, v)} in
    megawavelengths: the points imaging saved beside the images, or, for a
    session imaged before it saved them, those of the split while it is
    still on disk. A band with neither is left out."""
    import numpy as np
    points = {}
    for subband in layout.SUBBANDS:
        saved = ctx.path(layout.uv_file(row['field'], subband))
        split = ctx.path(layout.split_ms(row['field'], subband))
        if os.path.exists(saved):
            with np.load(saved) as kept:
                points[subband] = (kept['u'], kept['v'])
        elif os.path.isdir(split):
            from .steps import imaging       # here: reading a split needs CASA's Python
            tracks = imaging.uv_tracks(split)
            if len(tracks['u']):
                points[subband] = imaging.uv_points(tracks['u'], tracks['v'])
    return points


def table_columns():
    """The description of the two tables: each column of COLUMNS as the
    session's tables describe it, or as OWN_TABLE does"""
    described = {}
    for column in association.ASSOCIATION_TABLE + catalog_columns.FIELD_TABLE + OWN_TABLE:
        described[column[0]] = column
    columns = []
    for name in COLUMNS:
        columns.append(described[name])
    return columns


def count(sessions):
    """Set what each session has scored and passing, which the overview of
    the PDF and the rollup's lines show"""
    for session in sessions:
        session['scored'] = 0
        session['passing'] = 0
        for row in session['rows']:
            if row['lr'] is not None:
                session['scored'] += 1
            if row['passes']:
                session['passing'] += 1


def write(out_dir, sessions, rows, by_fermi, cutoff, fermi_path, cards):
    """Write shortlist.fits and shortlist.pdf into ``out_dir``. ``rows`` =
    the scored rows of every session, repeats marked and the cutoff applied
    (``by_fermi`` is what apply_cutoff returned); ``cards`` go into the
    header of the table. Returns (the rows that pass, how many Fermi sources
    have a page)."""
    rows = sorted(rows, key=fermi_order)
    passing = [row for row in rows if row['passes']]
    tables.write_fits(os.path.join(out_dir, 'shortlist.fits'), table_columns(), passing, cards)
    ctx_of = {}
    for session in sessions:
        ctx_of[session['code']] = session['ctx']
    panels = merge_panels(sessions)
    fermi_total = len(panels)             # before add_scored: the Fermi sources the sessions pointed at
    counted = [row for row in rows if row['rank_in_fermi'] is not None]
    add_scored(panels, counted, fermi_path)
    points = []
    for row in counted:
        points.append((row, center_of(panels[row['fermi']], row)))
    entries = []
    for fermi, group in by_fermi.items():
        items = []
        ratios = {}
        for row in group:               # best first
            ratios.setdefault(schedule.normalize(row['field']), []).append(row['lr'])
            if row['passes']:
                items.append({'row': row, 'sheet': image_block(ctx_of[row['session']], row),
                              'uv': uv_block(ctx_of[row['session']], row)})
        if items:
            entries.append({'panel': panels[fermi], 'items': items, 'ratios': ratios})
    entries.sort(key=lambda entry: entry['panel']['name'])
    plots.shortlist_pdf(os.path.join(out_dir, 'shortlist.pdf'), cutoff, sessions, points, entries,
                        association.CIRCLE_ARCMIN, association.SIGMA_PER_95, fermi_total=fermi_total)
    return passing, len(entries)
