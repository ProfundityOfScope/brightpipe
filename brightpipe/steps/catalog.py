"""
The session's tables from the imaged splits:

- catalog_fields.ecsv: one row per science field with its class and its two
  subbands (a field has one source or none);
- catalog.ecsv: one row per science split as its image shows it, with the
  PyBDSF components of a cleaned image (pybdsf.py; no flux of a source is
  taken from them);
- calibrators.ecsv: a quality check of the calibrator images;
- imaging_summary.txt, a printed line per image, and the summary plots.

Every number here was measured by the imaging step; this step only reads its
records (ctx.sources, a record per split, and ctx.detections, the joint
image of each field and the fits at its brightest pixel) and needs no CASA.
The two thresholds that decide the classes are in classes.py.

Fluxes in catalog_fields.ecsv, with their errors and limits, are divided by
the primary-beam gain of the phase center (``<band>_pb``; the model and its
origin are at the top of primarybeam.py). Every signal-to-noise ratio, and
every column of catalog.ecsv, is as observed.
"""

REQUIRES = ('imaging',)   # steps that must be complete first
CLUSTER_ARCSEC = 1.0      # phase centers closer than this are one candidate

import os
import numpy as np

from .. import layout, plots, primarybeam, pybdsf, schedule, tables
from .imaging import JOINT, band_offset
from ..classes import DETECT_SNR, FIT_SNR, DUAL, SINGLE, NONE, NO_DATA, FOUND
from ..catalog_columns import SPLIT_COLUMNS, FIELD_COLUMNS, CAL_COLUMNS, TABLES


def run(ctx):
    suffix = '.subset' if ctx.field_subset else ''
    os.makedirs(ctx.path(layout.CATALOG), exist_ok=True)
    check_sources(ctx)
    split_rows = []
    field_rows = []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        for subband, split in subbands.items():
            split_rows.extend(split_rows_for(ctx, split))
        field_rows.append(field_row_for(ctx, field, subbands, ctx.detections[field]))
    cluster(field_rows)
    cal_rows = calibrator_rows(ctx)

    rows_of = {'catalog': split_rows, 'catalog_fields': field_rows, 'calibrators': cal_rows}
    for name, columns in TABLES.items():
        tables.write(ctx.path(layout.CATALOG, f'{name}{suffix}.ecsv'), columns, rows_of[name])
        old = ctx.path(layout.CATALOG, f'{name}{suffix}.csv')       # the same table as written before 2026-12-10
        if os.path.exists(old):
            os.remove(old)
    write_table(ctx, field_rows, suffix)
    make_plots(ctx, field_rows, suffix)
    ctx.thresholds = {'detect_snr': DETECT_SNR, 'fit_snr': FIT_SNR}     # what the classes were decided at, for the rollup
    ctx.save()
    classes = {}
    for row in field_rows:
        classes[row['class']] = classes.get(row['class'], 0) + 1
    print(f"[catalog] {len(field_rows)} science fields: "
          + ', '.join(f'{n} {c}' for c, n in sorted(classes.items()))
          + f"; {len(split_rows)} split rows, {len(cal_rows)} calibrator rows -> {layout.CATALOG}/")
    print(f'[catalog] thresholds: joint image {DETECT_SNR:g} sigma, fit of a band {FIT_SNR:g} sigma')
    noise = noise_control(field_rows)
    if noise:
        print(f"[catalog] the {noise['fields']} fields with nothing found: the joint image reaches {noise['peak']} and "
              f"-{noise['negative']} sigma at most, the fit of the weaker band {noise['weaker']} ({noise['field']})")


def check_sources(ctx):
    """Raise when the imaging step's record of a science field is older than
    this code, which reads the fits made at the joint image's brightest
    pixel (2026-12-15): the session needs its images made again."""
    for field in ctx.sources:
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        source = (ctx.detections or {}).get(field, [])
        if source is not None and ('fit' not in source or 'radec' not in source):     # None: no subband was imaged
            raise RuntimeError(f'[catalog] {field} was imaged by an earlier version of brightpipe, which did not '
                               'record what the catalog needs; rerun with -f imaging')


def noise_control(field_rows):
    """What noise alone does, from the fields with nothing found: the
    highest and the deepest pixel of their joint images, and the highest fit
    of the weaker band at the brightest one, in sigma. Both thresholds
    should stay above what they face here."""
    peaks, negatives, weaker = [], [], []
    for row in field_rows:
        if row['class'] != NONE or row['joint_snr'] is None:
            continue
        peaks.append(row['joint_snr'])
        negatives.append(row['joint_neg_snr'])
        if row['lower_snr'] is not None and row['upper_snr'] is not None:
            weaker.append((min(row['lower_snr'], row['upper_snr']), row['field']))
    if not weaker:
        return None
    highest = max(weaker)
    return {'fields': len(peaks), 'peak': max(peaks), 'negative': max(negatives), 'weaker': highest[0],
            'field': highest[1]}


def split_rows_for(ctx, split):
    """The catalog rows of one science split: the PyBDSF components at the
    pixel of the field's source; one bare row when nothing was detected and
    so nothing cleaned"""
    base = {'session': ctx.session_name, 'field': split['field'],
            'subband': split['subband'], 'freq_hz': split['freq'], 'pc_ra': split['ra'],
            'pc_dec': split['dec'], 'off_axis_arcmin': split.get('pointing_offset_arcmin'), 'pb': beam_gain(split),
            'n_ant': split.get('n_ant'), 'flagged': split['flagged'], 'rms_pred': split.get('rms_natural')}
    if split.get('skipped') or split.get('peak_snr') is None:
        return [tables.row(SPLIT_COLUMNS, base, note=split.get('skipped') or 'not imaged')]
    ra, dec = split['peak_radec']
    base.update(rms=split['rms'], peak=split['peak'], detect_snr=split['peak_snr'],
                neg_peak_snr=split['neg_peak_snr'], peak_ra=ra, peak_dec=dec,
                peak_offset_mas=split['offset_mas'], detected=split['peak_snr'] >= DETECT_SNR,
                flux_limit=DETECT_SNR * split['rms'])
    if not split.get('fits'):       # nothing was cleaned, so there is nothing to fit
        return [tables.row(SPLIT_COLUMNS, base, n_src=0)]
    base['resid_rms'] = split.get('resid_rms')
    return pybdsf.fit(ctx, split, base, split['fits'], split['clean_pixel'], split['cutout_blc'],
                      f'{split["image_prefix"]}_srl.csv')


# ----------------------------------------------------------------------
# per field
def fit_snr(fit, split):
    """The flux fitted to a band over the rms of its dirty image; None for a
    fit that failed"""
    if fit is None:
        return None
    return fit['flux'] / split['rms']


def bands_that_count(source, subbands):
    """The bands whose fit reaches FIT_SNR. A source in the joint image is a
    detection whatever its bands do, so when neither reaches it the one with
    the higher ratio is taken alone."""
    ratios = {}
    for name, fit in source['fit'].items():
        ratio = fit_snr(fit, subbands[name])
        if ratio is not None and ratio > 0:
            ratios[name] = ratio
    names = [name for name in ratios if ratios[name] >= FIT_SNR]
    if not names and ratios:
        names = [max(ratios, key=ratios.get)]
    return names


def classify(source, counting):
    """The class of a field from its joint image and the bands that count"""
    if source['snr'] < DETECT_SNR:
        return NONE
    if len(counting) == 2:
        return DUAL
    return SINGLE


def unimaged_class(subbands):
    """The class of a field where no subband was imaged: 'no data' when every
    one was skipped for want of antennas, 'none' for a duplicate phase center"""
    present = 0
    short = 0
    for split in subbands.values():
        if split:
            present += 1
            if split.get('skipped') and not split.get('duplicate_of'):
                short += 1
    if present and short == present:
        return NO_DATA
    return NONE


def beam_gain(split):
    """Primary-beam power at a split's phase center and frequency, or None
    when the key file gave no offset for it"""
    offset = split.get('pointing_offset_arcmin')
    if offset is None or split.get('freq') is None:
        return None
    return round(primarybeam.pb_gain(offset, split['freq']), 4)


def beam_corrected(flux, err, split):
    """(flux, error, note) of a band with the primary beam taken out: both
    divided by the gain at the phase center, and the beam's own error added
    in quadrature. ``err`` is None for a limit and stays so. Under
    primarybeam.PB_MIN_GAIN there is no flux, and the note says so. The
    pattern and its error are explained at the top of primarybeam.py."""
    gain = beam_gain(split)
    if gain is None:
        return flux, err, None
    if gain < primarybeam.PB_MIN_GAIN:
        return None, None, f'primary beam {gain:.2f}, under {primarybeam.PB_MIN_GAIN:g}: no flux'
    if err is None:
        return flux / gain, None, None
    beam = flux * primarybeam.pb_error(split['pointing_offset_arcmin'], split['freq'])
    return flux / gain, float(np.hypot(err, beam)) / gain, None


def spectral_index(row):
    """(alpha, error, note) between the two bands of a field's row: a value
    when both count; a limit, with the note '<' or '>', when one does and
    the other has a limit; nothing when a band has no flux at all"""
    lower, upper = row['lower_flux'], row['upper_flux']
    if lower is None or upper is None or (row['lower_is_limit'] and row['upper_is_limit']):
        return None, None, ''
    ratio = np.log(row['upper_freq_hz'] / row['lower_freq_hz'])
    alpha = round(float(np.log(upper / lower) / ratio), 2)
    if row['lower_is_limit']:
        return alpha, None, '>'
    if row['upper_is_limit']:
        return alpha, None, '<'
    err = float(np.hypot(row['upper_flux_err'] / upper, row['lower_flux_err'] / lower) / ratio)
    return alpha, round(err, 2), ''


def band_cells(name, split, fit, found, counts):
    """What one imaged band adds to the row of its field, and the notes that
    go with it. The fit is written whether the band counts or not. The flux
    is the fit's when it counts, else an upper limit: FIT_SNR times the rms
    at a source, DETECT_SNR times the rms in a field with nothing found."""
    cells = {f'{name}_rms': split['rms']}
    said = []
    if fit is None:
        said.append(f'{name}: uvmodelfit failed')
    else:
        cells[f'{name}_fit_flux'] = fit['flux']
        cells[f'{name}_snr'] = round(fit_snr(fit, split), 2)
        cells[f'{name}_fit_east_mas'] = round(fit['moved_mas'][0], 2)
        cells[f'{name}_fit_north_mas'] = round(fit['moved_mas'][1], 2)
    if counts:
        flux, err = fit['flux'], split['rms']
        if cells[f'{name}_snr'] < FIT_SNR:
            said.append(f'no band reaches {FIT_SNR:g} sigma, {name} is the best there is')
    else:
        flux, err = (FIT_SNR if found else DETECT_SNR) * split['rms'], None
        if found:
            said.append(f'{name}: under {FIT_SNR:g} sigma, its flux is a limit')
    flux, err, beam_note = beam_corrected(flux, err, split)
    if beam_note:
        said.append(f'{name}: {beam_note}')
    cells[f'{name}_flux'] = flux
    cells[f'{name}_flux_err'] = err
    if flux is not None:
        cells[f'{name}_is_limit'] = not counts
    return cells, said


def field_row_for(ctx, field, subbands, source):
    """The row of one science field from its joint image and fits (of a
    detection, or at the brightest noise pixel of a field without one), or a
    bare row when no subband was imaged"""
    info = ctx.field_info(field) or {}
    first = None
    notes = []
    for name, split in subbands.items():
        if split and first is None:
            first = split
        if split and split.get('skipped'):
            notes.append(f'{name}: {split["skipped"]}')
    base = {'session': ctx.session_name, 'field': field, 'pointing': info.get('pointing'),
            'vlass': info.get('vlass'), 'off_axis_arcmin': first.get('pointing_offset_arcmin'),
            'pc_ra': first['ra'], 'pc_dec': first['dec']}
    for name, split in subbands.items():
        if split:
            base[f'{name}_n_ant'] = split.get('n_ant')
            base[f'{name}_freq_hz'] = split.get('freq')
            base[f'{name}_pb'] = beam_gain(split)
    if source is None:
        return tables.row(FIELD_COLUMNS, base, note='; '.join(notes), **{'class': unimaged_class(subbands)})
    counting = bands_that_count(source, subbands)
    kind = classify(source, counting)
    found = kind in FOUND
    row = tables.row(FIELD_COLUMNS, base, joint_snr=round(source['snr'], 2), joint_rms=source['rms'],
                     joint_neg_snr=round(source['neg_snr'], 2), **{'class': kind})
    for name, fit in source['fit'].items():
        cells, said = band_cells(name, subbands[name], fit, found, found and name in counting)
        row.update(cells)
        if found:
            notes.extend(said)
    if found:
        row['found_in'] = JOINT if len(source['bands']) == 2 else source['bands'][0]
        row['ra'], row['dec'] = source['radec']
        row['offset_mas'] = round(float(np.hypot(*source['offset_mas'])), 2)
        # No position error is given: the joint image's peak can still sit on a sidelobe of its beam
        # on a poor snapshot, which no formula in beam and SNR covers
        row['beam_pa'] = source['beam'][2]
        row['alpha'], row['alpha_err'], row['alpha_note'] = spectral_index(row)
    row['note'] = '; '.join(notes)
    return row


def field_classes(field_rows):
    """{field: class}"""
    kinds = {}
    for row in field_rows:
        kinds[row['field']] = row['class']
    return kinds


def cluster(rows):
    """Candidate ids for science phase centers within CLUSTER_ARCSEC of each
    other (the same VLASS source correlated in two pointings); the field with
    the highest SNR in the joint image is primary"""
    centers = []
    for row in rows:
        placed = False
        for ra0, dec0, members in centers:
            sep = schedule.separation_arcmin(row['pc_ra'], row['pc_dec'], ra0, dec0) * 60
            if sep <= CLUSTER_ARCSEC:
                members.append(row)
                placed = True
                break
        if not placed:
            centers.append((row['pc_ra'], row['pc_dec'], [row]))
    for n, (ra0, dec0, members) in enumerate(centers, start=1):
        best = max(members, key=lambda r: r['joint_snr'] or 0)
        for row in members:
            row['candidate_id'] = f'C{n:03d}'
            row['is_primary'] = row is best


def calibrator_rows(ctx):
    rows = []
    for field, subbands in ctx.sources.items():
        if ctx.is_science(field):
            continue
        for subband, split in subbands.items():
            row = tables.row(CAL_COLUMNS, {'session': ctx.session_name, 'field': field,
                                     'subband': subband, 'role': ctx.role(field),
                                     'n_ant': split.get('n_ant'), 'flagged': split['flagged'],
                                     'flux_center': split.get('flux_center')})
            if split.get('cleaned'):
                row.update(flux_model=split['flux_model'], resid_rms=split['resid_rms'],
                           peak_offset_mas=split['offset_mas'], niter_done=split['niter_done'],
                           clean_ok=split['clean_ok'])
                if split.get('flux_center'):
                    row['model_over_center'] = round(split['flux_model'] / split['flux_center'], 3)
                if split['resid_rms']:
                    row['dynamic_range'] = round(split['flux_model'] / split['resid_rms'], 1)
            rows.append(row)
    return rows


# ----------------------------------------------------------------------
# outputs
def write_table(ctx, field_rows, suffix):
    """imaging_summary.txt: one line per imaged split, science and calibrators"""
    kinds = field_classes(field_rows)
    lines = [f'{"field":10} {"sb":5} {"role":9} {"ant":>3} {"flag":>5} {"pred":>5} {"rms":>5} '
             f'{"ratio":>5} {"peak":>7} {"snr":>5} {"neg":>5} {"offset":>6}  state',
             f'{"":10} {"":5} {"":9} {"":>3} {"":>5} {"uJy":>5} {"uJy":>5} {"":>5} {"mJy":>7} '
             f'{"":>5} {"":>5} {"mas":>6}']
    for field, subbands in ctx.sources.items():
        if not ctx.wanted(field):
            continue
        for subband, split in subbands.items():
            role = ctx.role(field) or '?'
            if split.get('skipped'):
                lines.append(f'{field:10} {subband:5} {role:9} {split.get("n_ant", 0):3d} '
                             f'{split["flagged"]:5.0%} {"":>5} {"":>5} {"":>5} {"":>7} {"":>5} {"":>5} '
                             f'{"":>6}  skipped: {split["skipped"]}')
                continue
            if split.get('peak_snr') is None:
                continue
            state = kinds.get(field, 'cal') if ctx.is_science(field) else 'cal'
            if split.get('cleaned'):
                state += ', cleaned' if split.get('clean_ok') else ', clean failed'
            pred = split.get('rms_natural')
            lines.append(f'{field:10} {subband:5} {role:9} {split["n_ant"]:3d} {split["flagged"]:5.0%} '
                         f'{(pred or 0) * 1e6:5.0f} {split["rms"] * 1e6:5.0f} '
                         f'{(split["rms_ratio"] or 0):5.2f} {split["peak"] * 1e3:7.2f} {split["peak_snr"]:5.1f} '
                         f'{split["neg_peak_snr"]:5.1f} {split["offset_mas"]:6.0f}  {state}')
    with open(ctx.path(layout.CATALOG, f'imaging_summary{suffix}.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


SHEET_MAJORS = 3.45       # half-width of a source's picture, in major axes of the beam


def sheet_row(ctx, source, name, kind):
    """One block of the detections sheet: the joint image around the source,
    cleaned there, which the shortlist shows too"""
    center = source['offset_mas']
    half_image = source['imsize'] // 2
    blc = source['cutout_blc']
    what = 'joint image' if len(source['bands']) == 2 else f'{source["bands"][0]} band only'
    if not source['cleaned']:
        what += ', not cleaned'
    panel = {'label': f'{what}: {source["snr"]:.1f} sigma\n{np.hypot(*center):.0f} mas from the phase center',
             'peak': center, 'beam': source['beam'], 'fits': ctx.path(source['fits']), 'cell': source['cell'],
             'origin': (half_image - blc[0], half_image - blc[1])}
    return {'field': name, 'class': kind, 'center': center, 'bands': [panel], 'half': SHEET_MAJORS * source['beam'][1]}


def make_plots(ctx, field_rows, suffix):
    os.makedirs(ctx.path(layout.PLOTS), exist_ok=True)
    session = ctx.session_name
    kinds = field_classes(field_rows)
    rows = []
    for row in field_rows:
        if row['class'] not in FOUND:
            continue
        rows.append(sheet_row(ctx, ctx.detections[row['field']], row['field'], row['class']))
    points = []
    peaks = []
    offsets = []
    pos, neg = [], []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        kind = kinds.get(field, NONE)
        source = ctx.detections[field]
        if source is not None:
            pos.append(source['snr'])
            neg.append(source['neg_snr'])
        offset = band_offset(subbands.get('lower'), subbands.get('upper'))
        if offset is not None:
            offsets.append((field, kind, offset[0], offset[1]))
        for subband, split in subbands.items():
            if split.get('peak_snr') is None:
                continue
            peaks.append((field, subband, split['peak_offset_mas'][0], split['peak_offset_mas'][1],
                          split['peak_snr'], kind, split['box_arcsec']))
            if split.get('rms_natural'):
                points.append((field, subband, split['rms_natural'], split['rms'], kind))
    plots.detections_sheet(rows, ctx.path(layout.plot(f'detections{suffix}', 'catalog')), FOUND,
                           title=f'{session}: detections by class')
    plots.band_offsets(offsets, ctx.path(layout.plot(f'band_offsets{suffix}', 'catalog')), 1.0, 1.0,
                       title=f'{session}: how far apart the two subbands put their brightest pixel, in beam axes')
    plots.peak_positions(peaks, ctx.path(layout.plot(f'peak_positions{suffix}', 'catalog')),
                         title=f'{session}: brightest pixel of every science image in its search box')
    plots.rms_check(points, ctx.path(layout.plot(f'rms_check{suffix}', 'catalog')),
                    title=f'{session}: dirty-image rms against the prediction from the visibilities')
    plots.snr_hist(pos, neg, ctx.path(layout.plot(f'snr_hist{suffix}', 'catalog')), DETECT_SNR,
                   title=f'{session}: brightest and most negative pixel of the joint image of every field')
