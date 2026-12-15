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
records (ctx.sources, a record per split, and ctx.detections, the source of
each field) and needs no CASA.

Two kinds of number, kept apart. What an image shows (rms, peak, peak_snr and
every column of catalog.ecsv) is as observed; peak_snr, the brightest pixel
over the dirty-image rms, is the statistic every decision is made on. What
is reported of a source in catalog_fields.ecsv is taken further: the snr of a
band that counts is its peak over the residual rms (the dirty rms holds the
source's own sidelobes), its flux is the point source imaging fitted to its
visibilities, with the dirty rms as its error, and flux, error and limit are
divided by the primary-beam gain of the phase center (``<band>_pb``; the
model and its origin are at the top of primarybeam.py).
"""

REQUIRES = ('imaging',)   # steps that must be complete first
NOISE_CEILING_SNR = 6.11  # the deepest negative peak among the images of fields with nothing found: an image
                          # that holds a source has its sidelobes, which go negative too, so it says nothing
                          # about noise. BB435O alone (2026-12-09): replace with the value over all sessions.
                          # Every run prints the session's own measurement (session_ceiling) beside it.
CLUSTER_ARCSEC = 1.0      # phase centers closer than this are one candidate
LIMIT_SIGMA = 6.0         # flux limit of a band with nothing counted at the position: the detection threshold

import os
import numpy as np

from .. import layout, plots, primarybeam, pybdsf, schedule, tables
from .imaging import CLEAN_SNR, DETECT_SNR, BAND_SNR, OWN_PEAK_FRACTION, JOINT
from .imaging import beam_offsets, band_offset, counted
from ..classes import DUAL, SINGLE, CANDIDATE, NONE, NO_DATA, FOUND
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
    measured = session_ceiling(ctx, field_rows)
    if not ctx.field_subset:
        ctx.noise_ceiling = measured
    ctx.save()
    classes = {}
    for row in field_rows:
        classes[row['class']] = classes.get(row['class'], 0) + 1
    print(f"[catalog] {len(field_rows)} science fields: "
          + ', '.join(f'{n} {c}' for c, n in sorted(classes.items()))
          + f"; {len(split_rows)} split rows, {len(cal_rows)} calibrator rows -> {layout.CATALOG}/")
    if measured:
        print(f"[catalog] noise ceiling in use {NOISE_CEILING_SNR} sigma; this session measures {measured['snr']} "
              f"({measured['field']} {measured['subband']}, {measured['images']} images)")
        if measured.get('joint'):
            joint = measured['joint']
            print(f"[catalog] the joint images of the same fields measure {joint['snr']} "
                  f"({joint['field']}, {joint['images']} images)")
    chance = band_control(field_rows)
    if chance:
        print(f"[catalog] at the source a band counts from {BAND_SNR:g} sigma; at the brightest joint pixel of "
              f"{chance['fields']} fields without a detection the weaker band reaches {chance['snr']} at most ({chance['field']})")


def check_sources(ctx):
    """Raise when the imaging step's record of a science field is older than
    this code: made before the joint image decided the source (2026-12-11),
    or before the imaging step fitted the fluxes (2026-12-15). The catalog is
    built from that record, so the session needs its images made again."""
    for field in ctx.sources:
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        source = (ctx.detections or {}).get(field, [])
        if source is None:
            continue                # no subband was imaged
        old = isinstance(source, list) or 'via' not in source
        if not old and source['snr'] >= DETECT_SNR:
            for band, seen in source['bands'].items():
                if counted(source, band) and 'fit_flux' not in seen:
                    old = True
        if old:
            raise RuntimeError(f'[catalog] {field} was imaged by an earlier version of brightpipe, which did not '
                               'record what the catalog needs; rerun with -f imaging')


def band_control(field_rows):
    """The chance rate of a band counting, measured: in the fields without a
    detection the record sits on the brightest noise pixel of the joint
    image, so what the weaker band reads there is chance. The highest of
    them, in sigma."""
    highest = None
    searched = 0
    for row in field_rows:
        if row['class'] != NONE or row['joint_snr'] is None:
            continue
        if row['lower_detect_snr'] is None or row['upper_detect_snr'] is None:
            continue
        searched += 1
        weaker = min(row['lower_detect_snr'], row['upper_detect_snr'])
        if highest is None or weaker > highest[0]:
            highest = (weaker, row['field'])
    if highest is None:
        return None
    return {'snr': highest[0], 'field': highest[1], 'fields': searched}


def peak_position(split, offset_mas):
    """RA, Dec (deg) of a pixel of a split from its offset (mas east, north)
    to the phase center"""
    east, north = offset_mas
    dec = split['dec'] + north / 3.6e6
    ra = split['ra'] + east / 3.6e6 / np.cos(np.radians(split['dec']))
    return float(ra % 360), float(dec)


def split_rows_for(ctx, split):
    """The catalog rows of one science split: the PyBDSF components at the
    pixel it was cleaned at (``fitted_at``: its own brightest pixel, 'peak',
    or the pixel of the field's source, 'source'); one bare row when nothing
    was cleaned"""
    base = {'session': ctx.session_name, 'field': split['field'],
            'subband': split['subband'], 'freq_hz': split['freq'], 'pc_ra': split['ra'],
            'pc_dec': split['dec'], 'off_axis_arcmin': split.get('pointing_offset_arcmin'), 'pb': beam_gain(split),
            'n_ant': split.get('n_ant'), 'flagged': split['flagged'], 'rms_pred': split.get('rms_natural')}
    if split.get('skipped') or split.get('peak_snr') is None:
        return [tables.row(SPLIT_COLUMNS, base, note=split.get('skipped') or 'not imaged')]
    ra, dec = peak_position(split, split['peak_offset_mas'])
    base.update(rms=split['rms'], peak=split['peak'], detect_snr=split['peak_snr'],
                neg_peak_snr=split['neg_peak_snr'], peak_ra=ra, peak_dec=dec,
                peak_offset_mas=split['offset_mas'], detected=split['peak_snr'] >= DETECT_SNR,
                flux_limit=LIMIT_SIGMA * split['rms'])
    if not split.get('fits'):       # nothing was cleaned, so there is nothing to fit
        return [tables.row(SPLIT_COLUMNS, base, n_src=0)]
    base['resid_rms'] = split.get('resid_rms')
    at = 'peak' if split['clean_pixel'] == split['peak_pixel'] else 'source'
    return pybdsf.fit(ctx, split, dict(base, fitted_at=at), split['fits'], split['clean_pixel'], split['cutout_blc'],
                      f'{split["image_prefix"]}_srl.csv')


# ----------------------------------------------------------------------
# per field
def classify(source):
    """The class of a source from imaging's record of it. DETECT_SNR in the
    joint image of both bands, or in the search box of one band, is needed
    for any of the three found classes: dual-band when the other band
    reaches BAND_SNR at the source's pixel, else single-band, a detection
    above NOISE_CEILING_SNR and a candidate below. Every number here is a
    peak over the dirty-image rms, as the noise ceiling is. The rule in a
    sentence for the paper is at imaging.DETECT_SNR."""
    if source['snr'] < DETECT_SNR:
        return NONE
    for band in source['bands']:
        if band != source['home'] and counted(source, band):
            return DUAL
    if source['snr'] > NOISE_CEILING_SNR:
        return SINGLE
    return CANDIDATE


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


def session_ceiling(ctx, field_rows):
    """This session's own noise ceiling: the deepest negative peak (in sigma
    of the dirty image) among the science images of fields with nothing
    found, with the image it came from and how many images were searched"""
    quiet = set()
    for row in field_rows:
        if row['class'] == NONE:
            quiet.add(row['field'])
    deepest = None
    searched = 0
    for field, subbands in ctx.sources.items():
        if field not in quiet:
            continue
        for subband, split in subbands.items():
            if split.get('neg_peak_snr') is None:
                continue
            searched += 1
            if deepest is None or split['neg_peak_snr'] > deepest[0]:
                deepest = (split['neg_peak_snr'], field, subband)
    if deepest is None:
        return None
    measured = {'snr': round(deepest[0], 2), 'field': deepest[1], 'subband': deepest[2], 'images': searched,
                'in_use': NOISE_CEILING_SNR}
    # the same measure on the joint images of those fields
    deepest = None
    searched = 0
    for field in sorted(quiet):
        joint = (ctx.detections.get(field) or {}).get('joint')
        if not joint:
            continue
        searched += 1
        if deepest is None or joint['neg_snr'] > deepest[0]:
            deepest = (joint['neg_snr'], field)
    if deepest is not None:
        measured['joint'] = {'snr': round(deepest[0], 2), 'field': deepest[1], 'images': searched}
    return measured


def band_flux(seen, split):
    """(flux, error, note) of one band that counts toward a source: the point
    source the imaging step fitted to its visibilities (imaging.fit_band).
    The error is the rms of the dirty image; the fit's own formal error is
    smaller than the scatter it leaves, and uvmodelfit's component list does
    not hold it. When imaging got no fit the flux is the limit (returned as
    a negative error)."""
    if seen['fit_flux'] is None:
        return LIMIT_SIGMA * split['rms'], -1.0, f'{seen["fit_note"]}, {LIMIT_SIGMA:g} sigma limit'
    return seen['fit_flux'], split['rms'], seen['fit_note']


def band_snr(seen, split):
    """The SNR reported for a band that counts: its peak over the residual
    rms of the image cleaned at that pixel. None when the split was not
    cleaned there. The decisions stay on the dirty image (seen['snr'])."""
    if split.get('clean_pixel') != seen['pixel'] or not split.get('resid_rms'):
        return None
    return seen['peak'] / split['resid_rms']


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
    in quadrature to a measured one. A limit (negative error) stays a limit.
    Under primarybeam.PB_MIN_GAIN there is no flux, and the note says so. The
    pattern and its error are explained at the top of primarybeam.py."""
    gain = beam_gain(split)
    if flux is None or gain is None:
        return flux, err, None
    if gain < primarybeam.PB_MIN_GAIN:
        return None, None, f'primary beam {gain:.2f}, under {primarybeam.PB_MIN_GAIN:g}: no flux'
    if err is None or err < 0:
        return flux / gain, err, None
    beam = flux * primarybeam.pb_error(split['pointing_offset_arcmin'], split['freq'])
    return flux / gain, float(np.hypot(err, beam)) / gain, None


def spectral_index(lower, upper, fl, el, fu, eu):
    """alpha between the subbands with its error, or a limit when one band
    only has one (note '<' or '>'). A limit comes in as a negative error."""
    if fl is None or fu is None or not lower or not upper:
        return None, None, ''
    if el is not None and el < 0 and eu is not None and eu < 0:
        return None, None, ''           # two limits say nothing about the index
    ratio = np.log(upper['freq'] / lower['freq'])
    alpha = float(np.log(fu / fl) / ratio)
    if el is not None and el < 0:            # lower band is a limit: alpha is at least this
        return round(alpha, 2), None, '>'
    if eu is not None and eu < 0:
        return round(alpha, 2), None, '<'
    err = float(np.hypot(eu / fu, el / fl) / ratio)
    return round(alpha, 2), round(err, 2), ''


def band_cells(source, name, split, found, at):
    """What one imaged band adds to the row of its field: its cells, the
    notes that go with them, and whether its flux is a lower limit.
    ``found`` says whether the field has a source and ``at`` is the source's
    offset from the phase center. A limit leaves here with an error of -1;
    field_row_for turns that into the is_limit flag."""
    seen = source['bands'][name]
    cells = {f'{name}_detect_snr': round(seen['snr'], 2),
             f'{name}_rms': split['rms'],
             f'{name}_peak': seen['peak'],
             f'{name}_peak_fraction': round(seen['own_fraction'], 2)}
    said = []
    lower_limit = False
    if found and split['peak_snr'] >= DETECT_SNR:
        # a second peak in the box is not a second source: it is named here when it lies off the source's beam
        east = split['peak_offset_mas'][0] - at[0]
        north = split['peak_offset_mas'][1] - at[1]
        along, across = beam_offsets(east, north, split['beam'])
        if along ** 2 + across ** 2 > 1.0:
            said.append(f'{name}: the brightest pixel of its box, {split["peak_snr"]:.1f} sigma, '
                        f'is {np.hypot(east, north):.0f} mas from the source')
    if not found:
        # nothing found in the field: a limit, not the flux of its brightest noise peak
        flux, err = LIMIT_SIGMA * split['rms'], -1.0
    elif not counted(source, name):
        # under BAND_SNR at the source: a limit, not the flux of whatever is brightest elsewhere
        flux, err = LIMIT_SIGMA * split['rms'], -1.0
        said.append(f'{name}: {LIMIT_SIGMA:g} sigma limit, nothing counted')
    else:
        flux, err, fit_note = band_flux(seen, split)
        if fit_note:
            said.append(f'{name}: {fit_note}')
        moved = seen['fit_moved_mas']
        if moved is not None:
            cells[f'{name}_fit_east_mas'] = round(moved[0], 2)
            cells[f'{name}_fit_north_mas'] = round(moved[1], 2)
        snr = band_snr(seen, split)
        if snr is not None:
            cells[f'{name}_snr'] = round(snr, 1)
        if source['via'] == 'joint' and err >= 0 and seen['own_fraction'] < OWN_PEAK_FRACTION:
            # the band peaks on a sidelobe elsewhere: what it has at the source is less than the source
            lower_limit = True
            said.append(f'{name}: {seen["own_fraction"]:.2f} of its own brightest pixel at the source, '
                        'its flux is a lower limit and no index is given')
    flux, err, beam_note = beam_corrected(flux, err, split)
    if beam_note:
        said.append(f'{name}: {beam_note}')
    cells[f'{name}_flux'] = flux
    cells[f'{name}_flux_err'] = err
    if found and flux is not None:
        cells[f'{name}_is_lower_limit'] = lower_limit
    return cells, said, lower_limit


def field_row_for(ctx, field, subbands, source):
    """The row of one science field: its source as imaging recorded it (a
    detection, or the brightest noise peak of a field without one), or a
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
    kind = classify(source)
    found = kind in FOUND
    home = source['home']
    at = source['bands'][home]['offset_mas']        # the source: every band was read at this one position
    joint = source.get('joint')
    row = tables.row(FIELD_COLUMNS, base, home=home, **{'class': kind})
    if joint:
        row['joint_snr'] = round(joint['snr'], 2)
        row['joint_rms'] = joint['rms']
        row['joint_neg_snr'] = round(joint['neg_snr'], 2)
    lower_limits = False
    for name in source['bands']:
        cells, said, lower_limit = band_cells(source, name, subbands[name], found, at)
        row.update(cells)
        notes.extend(said)
        if lower_limit:
            lower_limits = True
    if found:
        row['found_in'] = JOINT if source['via'] == 'joint' else home
        row['ra'], row['dec'] = peak_position(subbands[home], at)
        row['offset_mas'] = round(float(np.hypot(at[0], at[1])), 2)
        # No position error is given: the joint image's peak can still sit on a sidelobe of its beam
        # on a poor snapshot, which no formula in beam and SNR covers
        row['beam_pa'] = joint['beam'][2] if source['via'] == 'joint' else subbands[home]['beam'][2]
        row['alpha'], row['alpha_err'], row['alpha_note'] = spectral_index(
            subbands.get('lower'), subbands.get('upper'), row['lower_flux'], row['lower_flux_err'],
            row['upper_flux'], row['upper_flux_err'])
        if lower_limits and row['alpha'] is not None:
            row['alpha'], row['alpha_err'], row['alpha_note'] = None, None, 'withheld'
    for name in source['bands']:        # a limit came with an error of -1; the table has a flag and no error
        if row[f'{name}_flux'] is None:
            continue
        err = row[f'{name}_flux_err']
        row[f'{name}_is_limit'] = err is not None and err < 0
        if row[f'{name}_is_limit']:
            row[f'{name}_flux_err'] = None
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
    the highest peak SNR is primary"""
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
        best = max(members, key=lambda r: max(r['lower_detect_snr'] or 0, r['upper_detect_snr'] or 0))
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


SHEET_MAJORS = 3.45       # half-width of a detections-sheet panel, in major axes of the larger beam


def sheet_row(ctx, subbands, source, name, kind):
    """One block of the detections sheet: the subbands of a field around its
    source. Each band shows what it has there, ringed when it counts."""
    home = source['home']
    center = source['bands'][home]['offset_mas']
    where = 'joint' if source['via'] == 'joint' else home
    beams = []
    bands = []
    for subband in layout.SUBBANDS:
        seen = source['bands'].get(subband)
        if seen is None:
            bands.append({'label': f'{subband}: not imaged'})
            continue
        split = subbands[subband]
        beams.append(split['beam'])
        snr = band_snr(seen, split)
        if snr is None or not counted(source, subband):
            snr = seen['snr']           # a band that does not count has only its dirty-image number
        label = f'{subband}: {seen["peak"] * 1e3:.2f} mJy, {snr:.1f} sigma\n'
        ring = seen['offset_mas']
        if subband == home:
            label += f'{np.hypot(center[0], center[1]):.0f} mas from the phase center'
        elif counted(source, subband):
            label += f'counted at the {where} peak'
        else:
            label += f'not counted: under {BAND_SNR:g} sigma'
            ring = None
        band = {'label': label, 'peak': ring, 'beam': split['beam']}
        if split.get('fits'):       # the band's cutout: around the source when it counts, else wherever it was cleaned
            half_image = split['imsize'] // 2
            blc = split['cutout_blc']
            band.update(fits=ctx.path(split['fits']), cell=split['cell'],
                        origin=(half_image - blc[0], half_image - blc[1]))
        else:
            band['blank'] = f'under {CLEAN_SNR:g} sigma:\nno image kept'
        bands.append(band)
    major = 0.0
    for beam in beams:
        major = max(major, beam[1])
    return {'field': name, 'class': kind, 'center': center, 'bands': bands, 'half': SHEET_MAJORS * major}


def make_plots(ctx, field_rows, suffix):
    os.makedirs(ctx.path(layout.PLOTS), exist_ok=True)
    session = ctx.session_name
    kinds = field_classes(field_rows)
    rows = []
    for row in field_rows:
        if row['class'] not in FOUND:
            continue
        rows.append(sheet_row(ctx, ctx.sources[row['field']], ctx.detections[row['field']],
                              row['field'], row['class']))
    points = []
    peaks = []
    offsets = []
    pos, neg = [], []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        kind = kinds.get(field, NONE)
        offset = band_offset(subbands.get('lower'), subbands.get('upper'))
        if offset is not None:
            offsets.append((field, kind, offset[0], offset[1]))
        for subband, split in subbands.items():
            if split.get('peak_snr') is None:
                continue
            pos.append(split['peak_snr'])
            neg.append(split['neg_peak_snr'])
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
    plots.snr_hist(pos, neg, ctx.path(layout.plot(f'snr_hist{suffix}', 'catalog')), CLEAN_SNR, DETECT_SNR,
                   title=f'{session}: brightest and most negative pixel of every science image')
