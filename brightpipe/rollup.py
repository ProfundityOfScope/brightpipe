"""
Every finished session gathered into one folder. Run it in the folder that
holds the session folders:

    python -m brightpipe.rollup [--lr <cutoff>]

Every session folder there whose catalog step is complete is read, the
others are named and left out, and everything is written into rollup/
(``--out`` names another folder; session folders named after the options
are read in place of every one found). A run first removes the files an
earlier run left there, so the folder always holds one run.

    summary.md           read this first: the sessions, what each was made
                         under, and the counts described below
    phase_centers.fits   a row per scheduled phase center of every session,
                         with a source or without: its row of the session's
                         field catalog, the Fermi ellipse it lies inside or
                         outside, why it has no image where it has none,
                         where the brightest pixel of its image sat, and
                         the score of its source
    bands.fits           the catalog.ecsv of every session: a row per band
                         of a phase center, and per PyBDSF source of one
    calibrators.fits     the calibrator check of every session
    sessions.fits        a row per session
    snr_hist.png         the brightest and the most negative pixel of the
                         joint image of every field of every session
    shortlist.fits       with --lr: the sources at the cutoff or above
    shortlist.pdf        with --lr: an overview, then a page per Fermi
                         source (shortlist.py)

The cutoff has no built-in value. Without ``--lr`` the two shortlist files
are not written and no source passes.

The counts in summary.md are what the sessions say of their own detections:

- what noise alone does, from the imaged fields with nothing found: their
  highest peak, their deepest negative, and how many reach each of LEVELS
  and the detection threshold in either sign. A field with a source is left
  out: its deep negatives belong to the beam pattern of the source;
- the sources found within NEAR sigma of the threshold, which is where a
  noise peak that passed would be;
- how often a phase center has a source, inside the Fermi ellipse it was
  scheduled for and outside it. A center outside is a VLASS source observed
  and reduced like every other, without a gamma-ray source to belong to;
- with a cutoff, the chance sources expected among the sources that pass.

They are counts: nothing is fitted to them. In the rates a place on the sky
counts once (``repeat_of``); in the noise every image counts.

The tables are FITS binary tables. Each column has its unit and a line on
what it holds, and the header names the code, the sessions read, the cutoff,
the Fermi catalog and the two thresholds of classes.py the sessions were
cataloged under. A blank number reads back blank; FITS has no blank for a
flag, so a flag of a row that has none (``inside95`` of a field without a
source) reads false: go by ``lr`` or ``fermi_scored`` being there.

Each session needs what shortlist.py lists. Runs under CASA's Python, like
the pipeline.
"""

import os
import json
import argparse
import statistics

from . import association, catalog_columns, layout, plots, provenance, schedule, shortlist, tables
from .classes import DETECT_SNR, FIT_SNR, DUAL, SINGLE, NONE, NO_DATA, FOUND

FOLDER = 'rollup'
# what a run writes, and removes of an earlier run before it writes
OWNED = ('summary.md', 'phase_centers.fits', 'bands.fits', 'calibrators.fits', 'sessions.fits', 'snr_hist.png',
         'shortlist.fits', 'shortlist.pdf')
LEVELS = (5.0, 5.5)         # with the detection threshold, the depths the noise peaks are counted at, in sigma
NEAR = 1.0                  # a source this many sigma above the threshold or less is listed in summary.md
FLAG_STAGES = ('importdata', 'tfcrop', 'applycal', 'rflag')     # the stages of the flag report sessions.fits keeps
IMAGED = 'imaged'
NOT_IN_DATA = 'not in the data'

# what phase_centers.fits adds to a row of catalog_fields.ecsv, before its columns ...
PLACE_TABLE = [
    ('fermi', str, None, 'Fermi source the pointing was aimed at'),
    ('ellipse', str, None, "'inside' or 'outside' the 95% ellipse of that Fermi source; blank when it has none"),
    ('ellipse_dist', float, None, 'distance from that Fermi position in units of its 95% ellipse; under 1 is inside'),
    ('on_disk', bool, None, 'the phase center is in the data of the session'),
    ('status', str, None, "'imaged', or why there is no image: 'duplicate of <field>' (the same position in another "
                          "pointing, imaged once), 'no data' (too few antennas), 'not imaged', 'not in the data'"),
]
# ... and after them
IMAGE_TABLE = [
    ('peak_east_mas', float, 'mas', 'brightest pixel of the joint image, east of the phase center; for every imaged '
                                    'field, with a source or without'),
    ('peak_north_mas', float, 'mas', 'the same, north of it'),
    ('box_arcsec', float, 'arcsec', 'half-width of the search box'),
    ('imsize', int, None, 'pixels across the image the brightest pixel was looked for in'),
    ('cell_mas', float, 'mas', 'size of a pixel'),
    ('beam_minor_mas', float, 'mas', 'minor axis (FWHM) of the beam of the joint image'),
    ('beam_major_mas', float, 'mas', 'its major axis'),
    ('fermi_scored', str, None, 'Fermi source the likelihood ratio is against: the nearest to the phase center; '
                                'blank for a field without a source'),
]
FIRST = ['session', 'field', 'pointing', 'vlass']
SCORED = shortlist.SCORE_COLUMNS + ['lr_cutoff', 'passes', 'rank_in_fermi']

# sessions.fits: a row per session read
SESSION_TABLE = [
    ('session', str, None, 'session code'),
    ('observed', str, None, 'start of the observation, UT'),
    ('antennas', int, None, 'antennas with data'),
    ('fermi_fields', int, None, 'Fermi sources the session pointed at'),
    ('phase_centers', int, None, 'science phase centers scheduled'),
    ('in_data', int, None, 'those in the data of the session'),
    ('imaged', int, None, 'those with a joint image'),
    ('dual', int, None, f'{DUAL}s'),
    ('single', int, None, f'{SINGLE}s'),
    ('nothing_found', int, None, 'imaged, nothing at the threshold'),
    ('duplicates', int, None, 'not imaged: the same position as another phase center of the session'),
    ('no_data', int, None, 'not imaged: too few antennas in every subband'),
    ('empty_max_snr', float, None, 'highest joint_snr among the fields with nothing found'),
    ('empty_max_neg_snr', float, None, 'deepest joint_neg_snr among them'),
    ('joint_rms', float, 'Jy/beam', 'median rms of the joint images'),
    ('lower_rms', float, 'Jy/beam', 'median rms of the images of the lower subband'),
    ('upper_rms', float, 'Jy/beam', 'median rms of the images of the upper subband'),
    ('flagged_importdata', float, None, 'flagged fraction of the session after the import, online flags applied'),
    ('flagged_tfcrop', float, None, 'the same after the flagging step'),
    ('flagged_applycal', float, None, 'the same after the calibration was applied'),
    ('flagged_rflag', float, None, 'the same after the last flagging, as the splits have it'),
    ('code', str, None, f"what its steps {', '.join(provenance.CODE_STEPS)} ran under"),
    ('casa', str, None, 'CASA version of its catalog step'),
    ('detect_snr', float, None, 'classes.DETECT_SNR its catalog was made under; blank when the session has none on record'),
    ('fit_snr', float, None, 'classes.FIT_SNR its catalog was made under; blank when the session has none on record'),
]


def phase_columns():
    """The description of phase_centers.fits: the columns of a session's
    field catalog, with PLACE_TABLE after the names and IMAGE_TABLE and the
    score of a source before the note"""
    described = {}
    for column in association.ASSOCIATION_TABLE + shortlist.OWN_TABLE:
        described[column[0]] = column
    cataloged = {}
    for column in catalog_columns.FIELD_TABLE:
        cataloged[column[0]] = column
    columns = [cataloged[name] for name in FIRST] + PLACE_TABLE + [described['repeat_of']]
    for name, column in cataloged.items():
        if name not in FIRST and name != 'note':
            columns.append(column)
    columns += IMAGE_TABLE
    for name in SCORED:
        columns.append(described[name])
    columns.append(cataloged['note'])
    return columns


PHASE_COLUMNS = tables.names(phase_columns())


# ----------------------------------------------------------------------
# a row per phase center
def status_of(row, splits):
    """'imaged' for a phase center with a joint image, else why it has none.
    ``splits`` = the records of its subbands."""
    if row['joint_snr'] is not None:
        return IMAGED
    for split in (splits or {}).values():
        if split and split.get('duplicate_of'):
            return f"duplicate of {schedule.normalize(split['duplicate_of'])}"
    if row['class'] == NO_DATA:
        return 'no data'
    return 'not imaged'


def ellipse_cells(fermi, center):
    """Where a scheduled center lies against the Fermi source its pointing
    was aimed at, from its entry in the session's panels"""
    cells = {'fermi': fermi}
    if center['ellipse_dist'] is not None:
        cells['ellipse'] = 'inside' if center['inside'] else 'outside'
        cells['ellipse_dist'] = round(center['ellipse_dist'], 3)
    return cells


def image_cells(record, splits):
    """What the imaging step recorded of the joint image of a field and
    catalog_fields.ecsv leaves out or gives for a source only"""
    east, north = record['offset_mas']
    minor, major = record['beam'][:2]
    return {'peak_east_mas': east, 'peak_north_mas': north, 'box_arcsec': splits[record['bands'][0]].get('box_arcsec'),
            'imsize': record['imsize'], 'cell_mas': record['cell'], 'beam_minor_mas': minor, 'beam_major_mas': major}


def center_rows(session):
    """A row per scheduled phase center of one session (what
    shortlist.read_session returned): those of its field catalog in its
    order, then the centers that are in the key file and not in the data"""
    ctx = session['ctx']
    scored = {}
    for row in session['rows']:
        scored[row['field']] = row
    aimed = {}          # field name as the key file has it: (Fermi source, its center there)
    for panel in session['panels']:
        for center in panel['centers']:
            aimed[center['name']] = (panel['name'], center)
    rows = []
    for field, cataloged in session['by_field'].items():
        splits = ctx.sources.get(field) or {}
        row = tables.row(PHASE_COLUMNS, cataloged, session=session['code'], on_disk=True,
                         status=status_of(cataloged, splits))
        fermi, center = aimed.pop(schedule.normalize(field), (None, None))
        if center is not None:
            row.update(ellipse_cells(fermi, center))
        record = (ctx.detections or {}).get(field)
        if record:
            row.update(image_cells(record, splits))
        if field in scored:
            row['fermi_scored'] = scored[field]['fermi']
            for column in shortlist.SCORE_COLUMNS:
                row[column] = scored[field][column]
        rows.append(row)
    for fermi, center in aimed.values():
        rows.append(tables.row(PHASE_COLUMNS, ellipse_cells(fermi, center), session=session['code'],
                               field=center['name'], pointing=center['pointing'], vlass=center['vlass'],
                               off_axis_arcmin=center['off_axis_arcmin'], pc_ra=center['ra'], pc_dec=center['dec'],
                               on_disk=False, status=NOT_IN_DATA))
    return rows


def score(sessions, cutoff):
    """(a row per phase center of every session, the scored rows the
    shortlist is made of, those by Fermi source). One marking of repeats
    serves both: it is made over every phase center, so a field with
    nothing found also gives way to the session that found a source there."""
    centers = []
    for session in sessions:
        centers += center_rows(session)
    shortlist.mark_repeats(centers)
    at = {}
    for row in centers:
        at[(row['session'], row['field'])] = row
        row['lr_cutoff'] = cutoff
        row['passes'] = False
    rows = []
    for session in sessions:
        for row in session['rows']:
            row['repeat_of'] = at[(row['session'], row['field'])]['repeat_of']
        rows += session['rows']
    by_fermi = shortlist.apply_cutoff(rows, cutoff)
    for row in rows:
        mine = at[(row['session'], row['field'])]
        mine['passes'] = row['passes']
        mine['rank_in_fermi'] = row['rank_in_fermi']
    shortlist.count(sessions)
    return centers, rows, by_fermi


# ----------------------------------------------------------------------
# the counts
def noise_peaks(rows, detect):
    """What noise alone does, from the imaged fields with nothing found:
    how many there are, their highest peak and deepest negative in sigma,
    and how many reach each of LEVELS and ``detect`` in either sign"""
    peaks = []
    negatives = []
    for row in rows:
        if row['status'] == IMAGED and row['class'] == NONE:
            peaks.append(row['joint_snr'])
            negatives.append(row['joint_neg_snr'])
    levels = LEVELS + (detect,)
    return {'fields': len(peaks), 'levels': levels, 'peak': max(peaks, default=None),
            'negative': max(negatives, default=None),
            'peaks': [sum(value >= level for value in peaks) for level in levels],
            'negatives': [sum(value >= level for value in negatives) for level in levels]}


def near_threshold(rows, detect):
    """The sources found within NEAR sigma of ``detect``, weakest first"""
    near = []
    for row in rows:
        if row['class'] in FOUND and row['joint_snr'] is not None and row['joint_snr'] < detect + NEAR:
            near.append(row)
    return sorted(near, key=lambda row: row['joint_snr'])


def detection_rate(rows, where):
    """How often a phase center ``where`` ('inside' or 'outside' its Fermi
    ellipse) has a source: (found, places imaged, found, centers in the
    data). A place counts once and only with an image; the centers in the
    data are every row, a duplicate and one without data among them."""
    places = []
    centers = []
    for row in rows:
        if row['ellipse'] != where:
            continue
        if row['status'] == IMAGED and not row['repeat_of']:
            places.append(row)
        if row['on_disk']:
            centers.append(row)
    return (sum(row['class'] in FOUND for row in places), len(places),
            sum(row['class'] in FOUND for row in centers), len(centers))


def alone(rows):
    """The rows of one session with its repeats marked as if no other
    session had been read, for the line of the session in the rates"""
    mine = [dict(row) for row in rows]
    shortlist.mark_repeats(mine)
    return mine


def median(values):
    kept = [value for value in values if value is not None]
    return statistics.median(kept) if kept else None


def thresholds_of(ctx):
    """(DETECT_SNR, FIT_SNR) the catalog of a session was made under;
    (None, None) for one cataloged before the step recorded them"""
    kept = ctx.thresholds or {}
    return kept.get('detect_snr'), kept.get('fit_snr')


def common_thresholds(sessions):
    """(DETECT_SNR, FIT_SNR) every session was cataloged under; None when
    they differ or a session has none on record"""
    seen = set()
    for session in sessions:
        seen.add(thresholds_of(session['ctx']))
    if len(seen) != 1:
        return None
    pair = seen.pop()
    return None if None in pair else pair


def session_row(session, rows, detect):
    """The row of one session in sessions.fits, from its rows of
    phase_centers.fits and what its state holds"""
    ctx = session['ctx']
    mine = [row for row in rows if row['session'] == session['code']]
    imaged = [row for row in mine if row['status'] == IMAGED]
    noise = noise_peaks(mine, detect)
    observed = ctx.observation or {}
    made = (ctx.ran or {}).get('catalog') or {}
    row = {'session': session['code'], 'observed': observed.get('start'),
           'antennas': len(observed['antennas']) if observed.get('antennas') else None,
           'fermi_fields': session['fermi'], 'phase_centers': len(mine),
           'in_data': sum(bool(r['on_disk']) for r in mine), 'imaged': len(imaged),
           'dual': sum(r['class'] == DUAL for r in mine), 'single': sum(r['class'] == SINGLE for r in mine),
           'nothing_found': noise['fields'],
           'duplicates': sum(r['status'].startswith('duplicate of') for r in mine),
           'no_data': sum(r['status'] == 'no data' for r in mine),
           'empty_max_snr': noise['peak'], 'empty_max_neg_snr': noise['negative'],
           'joint_rms': median([r['joint_rms'] for r in imaged]),
           'lower_rms': median([r['lower_rms'] for r in imaged]), 'upper_rms': median([r['upper_rms'] for r in imaged]),
           'code': provenance.step_codes(ctx), 'casa': made.get('casa')}
    row['detect_snr'], row['fit_snr'] = thresholds_of(ctx)
    report = ctx.path(layout.FLAG_REPORT)
    if os.path.exists(report):
        with open(report, encoding='utf-8') as f:
            for entry in json.load(f):
                if entry.get('stage') in FLAG_STAGES:
                    row[f"flagged_{entry['stage']}"] = entry.get('total')
    return row


def warnings(sessions):
    """Lines for what keeps the sessions from being one set: thresholds that
    differ or are not on record, and code that cannot be said to be one"""
    lines = []
    kept = {}
    for session in sessions:
        kept[session['code']] = thresholds_of(session['ctx'])
    missing = [code for code, pair in kept.items() if None in pair]
    if missing:
        lines.append(f"no thresholds on record for {', '.join(missing)}, cataloged before the step kept them: "
                     f'rerun with -f catalog to record them')
    known = {}
    for code, pair in kept.items():
        if None not in pair:
            known.setdefault(pair, []).append(code)
    if len(known) > 1:
        parts = [f"{', '.join(codes)} at {pair[0]:g} and {pair[1]:g}" for pair, codes in known.items()]
        lines.append(f"the sessions were cataloged under different thresholds: {'; '.join(parts)}")
    for pair, codes in known.items():
        if pair != (DETECT_SNR, FIT_SNR):
            lines.append(f"{', '.join(codes)} cataloged at {pair[0]:g} and {pair[1]:g}; classes.py now has "
                         f'{DETECT_SNR:g} and {FIT_SNR:g}')
    codes = {}
    for session in sessions:
        codes[session['code']] = provenance.session_code(session['ctx'])
    if len(sessions) > 1 and (None in codes.values() or len(set(codes.values())) > 1):
        lines.append('these sessions cannot be said to come from one version of the code '
                     f"({', '.join(provenance.CODE_STEPS)}): "
                     + '; '.join(f"{session['code']}: {provenance.step_codes(session['ctx'])}" for session in sessions))
    return lines


# ----------------------------------------------------------------------
# summary.md
def number(value, form='.2f'):
    return '-' if value is None else format(value, form)


def table(heads, lines):
    """A Markdown table"""
    text = ['| ' + ' | '.join(heads) + ' |', '|' + '---|' * len(heads)]
    for line in lines:
        text.append('| ' + ' | '.join(str(cell) for cell in line) + ' |')
    return text


def noise_line(name, rows, detect):
    noise = noise_peaks(rows, detect)
    return [name, noise['fields'], number(noise['peak']), number(noise['negative'])] + noise['peaks'] + noise['negatives']


def rate_line(name, rows):
    cells = [name]
    for where in ('inside', 'outside'):
        found, places, found_all, centers = detection_rate(rows, where)
        cells += [f'{found} of {places}', f'{found_all} of {centers}']
    return cells


def summary(sessions, left_out, centers, session_rows, cutoff, fermi_path, detect, passing, written):
    """The lines of summary.md. ``passing`` = the rows of the shortlist, None
    when no cutoff was given; ``written`` = the files of this run."""
    codes = [session['code'] for session in sessions]
    lines = [f"# Rollup of {len(sessions)} session{'s' if len(sessions) != 1 else ''}", '',
             f"Written {provenance.stamp()} by {provenance.code(provenance.software())}. Fermi catalog: "
             f'{os.path.basename(fermi_path)}. '
             + ('No cutoff was given, so no shortlist was written.' if cutoff is None else f'Cutoff: LR {cutoff:g}.'), '']
    for text in warnings(sessions):
        lines += [f'**Warning: {text}.**', '']

    lines += ['## Sessions', '']
    heads = ['session', 'observed', 'antennas', 'Fermi fields', 'phase centers', 'in the data', 'imaged', 'Dual-Band',
             'Single-Band', 'nothing found', 'duplicates', 'no data', 'median joint rms (uJy)']
    body = []
    for row in session_rows:
        rms = None if row['joint_rms'] is None else row['joint_rms'] * 1e6
        body.append([row['session'], row['observed'] or '-', number(row['antennas'], 'd'), row['fermi_fields'],
                     row['phase_centers'], row['in_data'], row['imaged'], row['dual'], row['single'], row['nothing_found'],
                     row['duplicates'], row['no_data'], number(rms, '.0f')])
    lines += table(heads, body) + ['']
    for row in session_rows:
        under = 'thresholds not on record'
        if row['detect_snr'] is not None and row['fit_snr'] is not None:
            under = f"thresholds {row['detect_snr']:g} and {row['fit_snr']:g}"
        lines.append(f"- {row['session']}: {row['code']}, CASA {row['casa'] or 'unknown'}, {under}")
    for name in left_out:
        lines.append(f'- {name}: {shortlist.LEFT_OUT}')
    lines.append('')

    levels = LEVELS + (detect,)
    lines += ['## Noise peaks: the imaged fields with nothing found', '',
              'The brightest and the most negative pixel of the joint image, over its rms. A field with a source is '
              'not counted: its deep negatives belong to the beam pattern of the source.', '']
    heads = (['session', 'fields', 'highest peak', 'deepest negative'] + [f'peaks >= {level:g}' for level in levels]
             + [f'negatives >= {level:g}' for level in levels])
    body = [noise_line(code, [row for row in centers if row['session'] == code], detect) for code in codes]
    if len(codes) > 1:
        body.append(noise_line('all', centers, detect))
    lines += table(heads, body) + ['']

    lines += [f'## Sources within {NEAR:g} sigma of the threshold ({detect:g})', '']
    near = near_threshold(centers, detect)
    for row in near:
        away = '' if row['offset_mas'] is None else f", {row['offset_mas']:.0f} mas from the phase center"
        lines.append(f"- {row['session']} {row['field']}: {row['class']}, {row['joint_snr']:.2f} sigma{away}")
    if not near:
        lines.append('none')
    lines.append('')

    lines += ['## Sources found inside and outside the Fermi ellipse', '',
              'A place is a position on the sky with an image, counted once however often it was scheduled: once in '
              'its session on the line of a session, once over all sessions on the last line. The centers in the data '
              'are every row, duplicates and centers without data among them.', '']
    heads = ['session', 'inside: found of places', 'inside: found of centers in the data',
             'outside: found of places', 'outside: found of centers in the data']
    body = [rate_line(code, alone([row for row in centers if row['session'] == code])) for code in codes]
    if len(codes) > 1:
        body.append(rate_line('all', centers))
    lines += table(heads, body) + ['']

    if passing is not None:
        by_fermi = {}
        for row in passing:
            by_fermi[row['fermi']] = by_fermi.get(row['fermi'], 0) + 1
        chance = sum(row['expected_chance'] or 0.0 for row in passing)
        lines += [f'## Shortlist at LR {cutoff:g}', '',
                  f'- sources at the cutoff or above: {len(passing)}',
                  f'- Fermi sources they belong to: {len(by_fermi)}',
                  f'- Fermi sources with more than one of them: {sum(n > 1 for n in by_fermi.values())}',
                  f'- chance sources expected inside the ellipses of those that pass (sum of expected_chance): {chance:.2f}',
                  '']

    lines += ['## Files', '']
    about = {'phase_centers.fits': f'{len(centers)} rows, one per scheduled phase center of every session',
             'bands.fits': 'the catalog.ecsv of every session',
             'calibrators.fits': 'the calibrator check of every session',
             'sessions.fits': 'a row per session',
             'snr_hist.png': 'brightest and most negative pixel of every joint image',
             'shortlist.fits': 'the sources at the cutoff or above',
             'shortlist.pdf': 'an overview, then a page per Fermi source'}
    for name in written:
        lines.append(f'- `{name}`: {about[name]}')
    return lines


# ----------------------------------------------------------------------
# the run
def header_cards(codes, cutoff, fermi_path, common):
    """What the header of every table says of the run that wrote it.
    ``common`` = what common_thresholds returned."""
    cards = [('CREATOR', provenance.code(provenance.software()), 'the code that wrote this table'),
             ('DATE', provenance.stamp().rstrip('Z'), 'when it was written, UTC'),
             ('SESSIONS', ' '.join(codes), 'sessions read'),
             ('FERMI', os.path.basename(fermi_path), 'Fermi catalog file'),
             ('RADESYS', 'ICRS', 'frame of ra and dec')]
    if cutoff is not None:
        cards.append(('LRCUTOFF', cutoff, 'likelihood ratio a source needs to pass'))
    if common:
        cards.append(('DETSNR', common[0], 'classes.DETECT_SNR of the sessions'))
        cards.append(('FITSNR', common[1], 'classes.FIT_SNR of the sessions'))
    else:
        cards.append(('THRESH', 'see sessions.fits', 'thresholds differ or are not on record'))
    return cards


def gathered(sessions, name):
    """The rows of catalog/<name>.ecsv of every session that has one"""
    rows = []
    for session in sessions:
        path = session['ctx'].path(layout.CATALOG, f'{name}.ecsv')
        if os.path.exists(path):
            rows += tables.read(path)
    return rows


def run(out_dir, session_dirs, cutoff, fermi_path, selected_path=None, left_out=()):
    """Read the sessions and write the folder; returns the rows of
    phase_centers.fits. ``cutoff`` None writes no shortlist. ``left_out``
    names session folders that were not read; each gets its line."""
    sessions = []
    for session_dir in session_dirs:
        session = shortlist.read_session(session_dir, fermi_path, selected_path)
        if session['code'] in [s['code'] for s in sessions]:
            raise ValueError(f"{session['code']} is given twice")
        sessions.append(session)
    centers, rows, by_fermi = score(sessions, cutoff)
    common = common_thresholds(sessions)
    detect = common[0] if common else DETECT_SNR
    session_rows = [session_row(session, centers, detect) for session in sessions]

    read = []
    for session in sessions:
        line = (f"{session['fermi']} Fermi fields, {session['fields']} phase centers in the data, {session['found']} sources found, "
                f"{session['scored']} scored")
        if cutoff is not None:
            line += f", {session['passing']} at LR {cutoff:g} or more"
        read.append((session['code'], line))
    for text in shortlist.session_lines(read, left_out):
        print(text)
    for text in warnings(sessions):
        print(f'warning: {text}')

    os.makedirs(out_dir, exist_ok=True)
    for name in OWNED:
        if os.path.exists(os.path.join(out_dir, name)):
            os.remove(os.path.join(out_dir, name))
    cards = header_cards([session['code'] for session in sessions], cutoff, fermi_path, common)
    centers.sort(key=lambda row: (row['session'], row['field']))
    tables.write_fits(os.path.join(out_dir, 'phase_centers.fits'), phase_columns(), centers, cards)
    tables.write_fits(os.path.join(out_dir, 'bands.fits'), catalog_columns.SPLIT_TABLE, gathered(sessions, 'catalog'), cards)
    tables.write_fits(os.path.join(out_dir, 'calibrators.fits'), catalog_columns.CAL_TABLE,
                      gathered(sessions, 'calibrators'), cards)
    tables.write_fits(os.path.join(out_dir, 'sessions.fits'), SESSION_TABLE, session_rows, cards)
    written = ['phase_centers.fits', 'bands.fits', 'calibrators.fits', 'sessions.fits']
    imaged = [row for row in centers if row['status'] == IMAGED]
    if plots.snr_hist([row['joint_snr'] for row in imaged], [row['joint_neg_snr'] for row in imaged],
                      os.path.join(out_dir, 'snr_hist.png'), detect,
                      title=f"{len(sessions)} session{'s' if len(sessions) != 1 else ''}: brightest and most negative "
                            'pixel of the joint image of every field'):
        written.append('snr_hist.png')
    passing = None
    if cutoff is not None:
        passing, pages = shortlist.write(out_dir, sessions, rows, by_fermi, cutoff, fermi_path, cards)
        written += ['shortlist.fits', 'shortlist.pdf']
    with open(os.path.join(out_dir, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(summary(sessions, left_out, centers, session_rows, cutoff, fermi_path, detect, passing,
                                  written)).rstrip('\n') + '\n')

    repeats = sum(bool(row['repeat_of']) for row in centers)
    print(f'phase_centers.fits: {len(centers)} rows, {len(imaged)} imaged, '
          f"{sum(row['class'] in FOUND for row in centers)} with a source, {repeats} repeat a place another row keeps")
    if passing is None:
        print('no cutoff given (--lr): no shortlist written')
    else:
        print(f'shortlist.fits: {len(passing)} sources at LR {cutoff:g} or more, on '
              f'{len(set(row["fermi"] for row in passing))} Fermi sources; shortlist.pdf: {pages} Fermi sources')
    print(f"{', '.join(['summary.md'] + written)} -> {out_dir}")
    return centers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--lr', type=float, default=None,
                        help='the likelihood ratio a source needs to be on the shortlist; without it no shortlist is written')
    parser.add_argument('sessions', nargs='*', help='session folders (default: every one in the current folder)')
    parser.add_argument('--out', default=FOLDER, help=f'the folder everything goes into (default: {FOLDER}/ in the current folder)')
    parser.add_argument('--fermi', default=association.PACKAGED_FERMI,
                        help='Fermi catalog FITS (default: the packaged 4FGL-DR3)')
    parser.add_argument('--selected', default=association.PACKAGED_SELECTION,
                        help='FITS table of the sources the selection chose (default: the packaged one)')
    args = parser.parse_args(argv)
    layout.send_casa_log(os.devnull)      # no CASA task runs here, so no log is kept
    sessions = args.sessions
    waiting = []
    if not sessions:
        sessions, waiting = shortlist.find_sessions(os.curdir)
        if not sessions:
            for text in shortlist.session_lines([], waiting):
                print(text)
            raise SystemExit("not running where I'd expect to: no session folders with a catalog here. "
                             'Run this in the folder that holds them, or name them after the options.')
    return run(args.out, sessions, args.lr, args.fermi, args.selected, left_out=waiting)


if __name__ == '__main__':
    main()
