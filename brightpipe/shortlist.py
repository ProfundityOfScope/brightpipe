"""
The shortlist of Fermi associations over several sessions. Run it in the
folder that holds the session folders:

    python -m brightpipe.shortlist --lr <cutoff>

Every session folder there that has its catalog is read, and the tables and
the PDF are written beside them. Run anywhere else it says so and stops;
``--out <dir>`` and session folders named after the cutoff override both.

Every source with a detection or candidate, in every session, is scored
against the Fermi catalog as the ``association`` step scores it; those whose
likelihood ratio reaches the cutoff make the shortlist. The cutoff has to be
given: none is built in. Written:

    associations_all.csv   every scored source, with a ``passes`` column
    shortlist.csv          the sources at the cutoff or above, best first
    shortlist.pdf          an overview, then a page per Fermi source: a map of
                           its ellipse and phase centers, and under it the
                           subband images of each of its sources that passed

Several sources of one Fermi source can pass, and all are kept:
``rank_in_fermi`` orders them. A field imaged in more than one session counts
once, from the session with the higher SNR; its rows from the other sessions
name that session in ``repeat_of`` and do not pass. The cutoff is on ``lr``;
``lr_disk`` is only shown.

Each session needs its catalog/, state.json, images/ and the key file in
input/. Runs under CASA's Python, like the pipeline.
"""

import os
import csv
import argparse

from . import association, layout, plots, schedule
from .classes import FOUND, better
from .context import PipelineContext

# what a row takes from the session's catalog_fields.csv, and from its score
FIELD_COLUMNS = ['pointing', 'vlass', 'ra', 'dec', 'pos_err_mas', 'lower_peak_snr', 'lower_flux', 'lower_flux_err',
                 'upper_peak_snr', 'upper_flux', 'upper_flux_err', 'alpha', 'alpha_err', 'alpha_note', 'note']
SCORE_COLUMNS = ['sep_arcmin', 'n', 'inside95', 'peak_mjy', 'snr', 'position_term', 'area95_arcmin2', 'density_deg2',
                 'expected_chance', 'lr', 'lr_disk']
COLUMNS = (['fermi', 'session', 'field', 'source', 'class'] + FIELD_COLUMNS[:-1] + SCORE_COLUMNS
           + ['lr_cutoff', 'passes', 'rank_in_fermi', 'repeat_of', 'note'])


def find_sessions(folder):
    """The session folders in ``folder``, by name: (those with their catalog,
    the names of those that have run but have no catalog yet)"""
    ready, waiting = [], []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.exists(os.path.join(path, PipelineContext.STATE_FILE)):
            continue
        if os.path.exists(os.path.join(path, layout.CATALOG, 'catalog_fields.csv')):
            ready.append(path)
        else:
            waiting.append(name)
    return ready, waiting


def read_session(session_dir, fermi_path, selected_path):
    """One session: its scored sources joined to their catalog rows, its
    Fermi panels, its counts, and its context for the images"""
    name = os.path.basename(os.path.normpath(session_dir))
    if not os.path.exists(os.path.join(session_dir, PipelineContext.STATE_FILE)):
        raise FileNotFoundError(f'{name}: no {PipelineContext.STATE_FILE}, not a session directory')
    ctx = PipelineContext.load(session_dir)
    code = ctx.session_code or ctx.session_id or name
    if ctx.detections is None:
        raise RuntimeError(f'{code}: state.json has no detections; rerun the session from imaging')
    fields_csv = os.path.join(session_dir, layout.CATALOG, 'catalog_fields.csv')
    by_source = {}
    fields = set()
    found = 0
    with open(fields_csv, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            by_source[(row['field'], int(row.get('source') or 1))] = row
            fields.add(row['field'])
            if row['class'] in FOUND:
                found += 1
    rows = []
    for scored in association.associate(fields_csv, fermi_path):
        field = by_source[(scored['field'], scored['source'])]
        row = {'fermi': scored['fermi'], 'session': code, 'field': scored['field'], 'source': scored['source'],
               'class': scored['class'], 'pc_ra': float(field['pc_ra']), 'pc_dec': float(field['pc_dec'])}
        for column in FIELD_COLUMNS:
            row[column] = field[column]
        for column in SCORE_COLUMNS:
            row[column] = scored[column]
        rows.append(row)
    key_path = schedule.find_key(os.path.join(session_dir, layout.INPUT))
    panels = association.selection_panels(key_path, fields_csv, fermi_path, selected_path)
    return {'code': code, 'ctx': ctx, 'rows': rows, 'panels': panels, 'fields': len(fields), 'found': found}


def mark_repeats(rows):
    """A field imaged in more than one session counts once: the rows of the
    session with the higher SNR stay, the others name it in ``repeat_of``"""
    best = {}       # field: (its highest SNR, the session that has it)
    for row in rows:
        snr = row['snr'] or 0.0
        if row['field'] not in best or snr > best[row['field']][0]:
            best[row['field']] = (snr, row['session'])
    for row in rows:
        kept = best[row['field']][1]
        row['repeat_of'] = '' if kept == row['session'] else kept


def apply_cutoff(rows, cutoff):
    """Set ``passes`` and ``rank_in_fermi``: a source passes with a ratio at
    the cutoff or above; the rank orders the scored sources of one Fermi
    source by ratio, 1 the highest. A repeat does neither."""
    by_fermi = {}
    for row in rows:
        row['lr_cutoff'] = cutoff
        row['passes'] = False
        row['rank_in_fermi'] = None
        if row['repeat_of'] or row['lr'] is None:
            continue
        row['passes'] = row['lr'] >= cutoff
        by_fermi.setdefault(row['fermi'], []).append(row)
    for group in by_fermi.values():
        group.sort(key=lambda row: -row['lr'])
        for k, row in enumerate(group):
            row['rank_in_fermi'] = k + 1
    return by_fermi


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
    """A source's block of subband images, as the detections sheet draws
    one; a band whose FITS is no longer on disk says so"""
    from .steps import catalog           # here: the step needs CASA's Python
    sources = ctx.detections[row['field']]
    sheet = catalog.sheet_row(ctx, row['field'], ctx.sources[row['field']], sources[row['source'] - 1],
                              row['field'], row['class'])
    for band in sheet['bands']:
        if band.get('fits') and not os.path.exists(band['fits']):
            del band['fits']
            band['blank'] = 'image not on disk'
    return sheet


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def run(out_dir, session_dirs, cutoff, fermi_path, selected_path=None):
    """Score the sessions, write the two tables and the PDF; returns every row"""
    sessions = []
    for session_dir in session_dirs:
        session = read_session(session_dir, fermi_path, selected_path)
        if session['code'] in [s['code'] for s in sessions]:
            raise ValueError(f"{session['code']} is given twice")
        sessions.append(session)
    rows = []
    for session in sessions:
        rows += session['rows']
    mark_repeats(rows)
    by_fermi = apply_cutoff(rows, cutoff)
    rows.sort(key=lambda row: (row['lr'] is None, -(row['lr'] or 0.0)))
    passing = [row for row in rows if row['passes']]

    ctx_of = {}
    ceilings = []
    for session in sessions:
        ctx_of[session['code']] = session['ctx']
        session['scored'] = 0
        session['passing'] = 0
        for row in session['rows']:
            if row['lr'] is not None:
                session['scored'] += 1
            if row['passes']:
                session['passing'] += 1
        line = (f"{session['code']}: {session['fields']} science fields, {session['found']} sources found, "
                f"{session['scored']} scored, {session['passing']} at LR {cutoff:g} or more")
        ceiling = session['ctx'].noise_ceiling
        if ceiling:
            ceilings.append(ceiling['snr'])
            line += f"; noise ceiling measured {ceiling['snr']} sigma, {ceiling['in_use']} in use"
        print(line)
    if len(ceilings) > 1:
        print(f'noise ceiling over these sessions: {max(ceilings)} sigma')
    repeats = sum(bool(row['repeat_of']) for row in rows)
    if repeats:
        print(f'{repeats} rows repeat a field that another session has at a higher SNR')

    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, 'associations_all.csv'), rows)
    write_csv(os.path.join(out_dir, 'shortlist.csv'), passing)
    print(f'associations_all.csv: {len(rows)} rows')
    print(f'shortlist.csv: {len(passing)} sources at LR {cutoff:g} or more, on '
          f'{len(set(row["fermi"] for row in passing))} Fermi sources')

    panels = merge_panels(sessions)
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
                items.append({'row': row, 'sheet': image_block(ctx_of[row['session']], row)})
        if items:
            entries.append({'panel': panels[fermi], 'items': items, 'ratios': ratios})
    entries.sort(key=lambda entry: -entry['items'][0]['row']['lr'])
    plots.shortlist_pdf(os.path.join(out_dir, 'shortlist.pdf'), cutoff, sessions, points, entries,
                        association.CIRCLE_ARCMIN, association.SIGMA_PER_95)
    print(f'shortlist.pdf: {len(entries)} Fermi sources')
    return rows


def drop_casa_log():
    """No CASA task runs here, so the log CASA opens in the current folder
    when it is imported holds only its banner: remove it"""
    try:
        from casatasks import casalog
    except ImportError:          # the CASA-free checks
        return
    opened = casalog.logfile()
    casalog.setlogfile(os.devnull)
    if opened and os.path.exists(opened) and os.path.getsize(opened) < 50000:
        os.remove(opened)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--lr', type=float, required=True, help='the likelihood ratio a source needs to be listed')
    parser.add_argument('sessions', nargs='*', help='session folders (default: every one in the current folder)')
    parser.add_argument('--out', default=os.curdir, help='where the tables and the PDF go (default: the current folder)')
    parser.add_argument('--fermi', default=association.PACKAGED_FERMI,
                        help='Fermi catalog FITS (default: the packaged 4FGL-DR3)')
    parser.add_argument('--selected', default=association.PACKAGED_SELECTION,
                        help='FITS table of the sources the selection chose (default: the packaged one)')
    args = parser.parse_args(argv)
    drop_casa_log()
    sessions = args.sessions
    if not sessions:
        sessions, waiting = find_sessions(os.curdir)
        for name in waiting:
            print(f'{name}: no catalog yet, left out')
        if not sessions:
            raise SystemExit("not running where I'd expect to: no session folders with a catalog here. "
                             'Run this in the folder that holds them, or name them after the cutoff.')
    return run(args.out, sessions, args.lr, args.fermi, args.selected)


if __name__ == '__main__':
    main()
