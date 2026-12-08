"""
The session's tables from the imaged splits: one row per science split
(PyBDSF components where imaging found a peak of CLEAN_SNR or better, the
limit otherwise), the two subbands paired per field with a class, candidates
clustered across pointings, a calibrator quality table, a printed table of
every image, and the summary plots. PyBDSF is optional; without it the rows
carry imaging's numbers.
"""

REQUIRES = ('imaging',)   # steps that must be complete first
DETECT_SNR = 6.0          # the one detection threshold, in either band
NOISE_CEILING_SNR = 6.22  # the deepest negative peak among the images of fields without a dual-band detection.
                          # BB435O alone (2026-12-08): replace with the value over all sessions. Every run
                          # prints the session's own measurement (session_ceiling) beside it.
MATCH_MAJORS = 3.0        # "same position" in two bands: inside an ellipse this many beam major axes along
MATCH_MINORS = 3.0        # the beam and this many minor axes across it (a peak can sit a comb tooth along)
CLUSTER_ARCSEC = 1.0      # phase centers closer than this are one candidate
LIMIT_SIGMA = 6.0         # flux limit of a band with nothing at the position: the detection threshold
FIT_BOX_MAJORS = 2        # half-size of the PyBDSF box around the peak, in beam major axes (the restored blob)
THRESH_PIX = 5.0          # PyBDSF pixel and island thresholds, in the fixed rms
THRESH_ISL = 3.0
FLAG_MAXSIZE_FWHM = 0.2   # PyBDSF drops a Gaussian whose ellipse at this fraction of its FWHM leaves the
                          # island; the beam's FWHM spans several comb teeth, so the default 0.5 drops every fit

import os
import csv
import numpy as np
try:
    import bdsf
except ImportError:       # optional
    bdsf = None

from .. import layout, plots
from .imaging import CLEAN_SNR
from ..classes import DUAL, SINGLE, CANDIDATE, NONE, NO_DATA, FOUND

SPLIT_COLUMNS = [
    'session', 'field', 'subband', 'freq_hz', 'pc_ra', 'pc_dec', 'n_ant', 'flagged',
    'rms', 'rms_pred', 'peak', 'peak_snr', 'neg_peak_snr', 'peak_ra', 'peak_dec',
    'offset_mas', 'detected', 'flux_limit', 'n_src', 'src_idx', 'ra', 'dec', 'ra_err',
    'dec_err', 'fit_peak', 'fit_peak_err', 'total', 'total_err', 'deconv_maj',
    'deconv_min', 'deconv_pa', 'note']
FIELD_COLUMNS = [
    'session', 'field', 'pointing', 'vlass', 'candidate_id', 'is_primary', 'class',
    'pc_ra', 'pc_dec', 'ra', 'dec', 'offset_mas', 'pos_err_mas', 'beam_pa',
    'lower_peak_snr', 'lower_rms', 'lower_peak', 'lower_flux', 'lower_flux_err',
    'upper_peak_snr', 'upper_rms', 'upper_peak', 'upper_flux', 'upper_flux_err',
    'alpha', 'alpha_err', 'alpha_note', 'sep_majors', 'sep_minors', 'bands_agree',
    'lower_n_ant', 'upper_n_ant', 'note']
CAL_COLUMNS = [
    'session', 'field', 'subband', 'role', 'n_ant', 'flagged', 'flux_center', 'flux_model',
    'model_over_center', 'resid_rms', 'dynamic_range', 'offset_mas', 'niter_done', 'clean_ok']


def run(ctx):
    suffix = '.subset' if ctx.field_subset else ''
    os.makedirs(ctx.path(layout.CATALOG), exist_ok=True)
    split_rows = []
    field_rows = []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        fits = {}
        for subband, src in subbands.items():
            rows = split_rows_for(ctx, src)
            split_rows.extend(rows)
            fits[subband] = rows
        field_rows.append(field_row(ctx, field, subbands, fits))
    cluster(ctx, field_rows)
    cal_rows = calibrator_rows(ctx)

    write_csv(ctx.path(layout.CATALOG, f'catalog{suffix}.csv'), SPLIT_COLUMNS, split_rows)
    write_csv(ctx.path(layout.CATALOG, f'catalog_fields{suffix}.csv'), FIELD_COLUMNS, field_rows)
    write_csv(ctx.path(layout.CATALOG, f'calibrators{suffix}.csv'), CAL_COLUMNS, cal_rows)
    write_table(ctx, field_rows, suffix)
    make_plots(ctx, field_rows, suffix)
    if not ctx.field_subset:
        ctx.noise_ceiling = session_ceiling(ctx, field_rows)
    ctx.save()
    classes = {}
    for row in field_rows:
        classes[row['class']] = classes.get(row['class'], 0) + 1
    print(f"[catalog] {len(field_rows)} science fields: "
          + ', '.join(f'{n} {c}' for c, n in sorted(classes.items()))
          + f"; {len(split_rows)} split rows, {len(cal_rows)} calibrator rows -> {layout.CATALOG}/")
    measured = session_ceiling(ctx, field_rows)
    if measured:
        print(f"[catalog] noise ceiling in use {NOISE_CEILING_SNR} sigma; this session measures {measured['snr']} "
              f"({measured['field']} {measured['subband']}, {measured['images']} images)")


# ----------------------------------------------------------------------
# per split
def _row(columns, base, **values):
    """A row with every column present, unset ones None"""
    row = dict.fromkeys(columns)
    row.update(base)
    row.update(values)
    return row


def peak_position(src):
    """RA, Dec (deg) of the dirty peak from its offset to the phase center"""
    east, north = src['peak_offset_mas']
    dec = src['dec'] + north / 3.6e6
    ra = src['ra'] + east / 3.6e6 / np.cos(np.radians(src['dec']))
    return float(ra % 360), float(dec)


def split_rows_for(ctx, src):
    """The catalog rows of one science split"""
    base = {'session': ctx.session_code or ctx.session_id, 'field': src['field'],
            'subband': src['subband'], 'freq_hz': src['freq'], 'pc_ra': src['ra'],
            'pc_dec': src['dec'], 'n_ant': src.get('n_ant'), 'flagged': src['flagged'],
            'rms_pred': src.get('rms_natural')}
    if src.get('skipped') or src.get('peak_snr') is None:
        return [_row(SPLIT_COLUMNS, base, note=src.get('skipped') or 'not imaged')]
    ra, dec = peak_position(src)
    base.update(rms=src['rms'], peak=src['peak'], peak_snr=src['peak_snr'],
                neg_peak_snr=src['neg_peak_snr'], peak_ra=ra, peak_dec=dec,
                offset_mas=src['offset_mas'], detected=src['peak_snr'] >= DETECT_SNR,
                flux_limit=LIMIT_SIGMA * src['rms'])
    if src['peak_snr'] < CLEAN_SNR:
        return [_row(SPLIT_COLUMNS, base, n_src=0)]
    return fit(ctx, src, base)


def fit(ctx, src, base):
    """PyBDSF inside FIT_BOX_MAJORS beam majors of the dirty peak, rms fixed,
    every component the size of the restoring beam (the measured beam): the
    survey's sources are points, and a free size along the ridge is
    unconstrained"""
    field, subband = src['field'], src['subband']
    if bdsf is None:
        return [_row(SPLIT_COLUMNS, base, note='PyBDSF not installed')]
    x = src['peak_pixel'][0] - src['cutout_blc'][0]      # the peak inside the cutout FITS
    y = src['peak_pixel'][1] - src['cutout_blc'][1]
    half = int(round(FIT_BOX_MAJORS * src['beam'][1] / src['cell']))
    box = (max(x - half, 0), x + half, max(y - half, 0), y + half)
    try:
        img = bdsf.process_image(ctx.path(src['fits']), thresh_isl=THRESH_ISL, thresh_pix=THRESH_PIX,
                                 mean_map='zero', rms_map=False, rms_value=src['rms'],
                                 trim_box=box, fix_to_beam=True, flag_maxsize_fwhm=FLAG_MAXSIZE_FWHM,
                                 quiet=True)
    except Exception as e:      # PyBDSF has died deep inside on some images
        note = f'bdsf {e.__class__.__name__}: {e}'
        print(f'[catalog] {field}/{subband}: {note}')
        return [_row(SPLIT_COLUMNS, base, note=note)]
    n_src = len(img.sources)
    base['n_src'] = n_src
    if n_src == 0:
        return [_row(SPLIT_COLUMNS, base, note='no PyBDSF component in the box')]
    srl_rel = f'{src["image_prefix"]}_srl.csv'
    img.write_catalog(outfile=ctx.path(srl_rel), format='csv', catalog_type='srl', clobber=True)
    src['srl'] = srl_rel
    rows = []
    for i, s in enumerate(img.sources):
        ra, dec = s.posn_sky_centroid
        rows.append(_row(SPLIT_COLUMNS, base, src_idx=i, ra=float(ra), dec=float(dec),
                         ra_err=float(s.posn_sky_centroidE[0]), dec_err=float(s.posn_sky_centroidE[1]),
                         fit_peak=float(s.peak_flux_max), fit_peak_err=float(s.peak_flux_maxE),
                         total=float(s.total_flux), total_err=float(s.total_fluxE),
                         deconv_maj=float(s.deconv_size_sky[0]), deconv_min=float(s.deconv_size_sky[1]),
                         deconv_pa=float(s.deconv_size_sky[2])))
    return rows


# ----------------------------------------------------------------------
# per field
def band_offset(a, b):
    """How far apart two splits put their peaks along and across the larger
    of their beams, in its major and minor axes; None when either has no peak"""
    if not a or not b or a.get('peak_offset_mas') is None or b.get('peak_offset_mas') is None:
        return None
    ref = a if a['beam'][1] >= b['beam'][1] else b
    minor, major, pa = ref['beam']
    east = b['peak_offset_mas'][0] - a['peak_offset_mas'][0]
    north = b['peak_offset_mas'][1] - a['peak_offset_mas'][1]
    angle = np.radians(pa)
    along = east * np.sin(angle) + north * np.cos(angle)
    across = east * np.cos(angle) - north * np.sin(angle)
    return abs(float(along)) / major, abs(float(across)) / minor


def same_position(a, b):
    """Peaks of two splits inside the MATCH_MAJORS by MATCH_MINORS ellipse"""
    offset = band_offset(a, b)
    if offset is None:
        return False
    return (offset[0] / MATCH_MAJORS) ** 2 + (offset[1] / MATCH_MINORS) ** 2 <= 1.0


def classify(lower, upper):
    """The class of a field from its two subbands' records. DETECT_SNR in
    either band is needed for any of the three found classes: dual-band when
    the other band's brightest pixel is at the same position, else
    single-band, a detection above NOISE_CEILING_SNR and a candidate below.
    'no data' when every subband was skipped for want of antennas."""
    present = 0
    short = 0
    for src in (lower, upper):
        if src:
            present += 1
            if src.get('skipped') and not src.get('duplicate_of'):
                short += 1
    if present and short == present:
        return NO_DATA
    snr = {}
    for name, src in (('lower', lower), ('upper', upper)):
        snr[name] = src.get('peak_snr') if src else None
    best = 0.0
    for value in snr.values():
        if value is not None and value > best:
            best = value
    if best < DETECT_SNR:
        return NONE
    if snr['lower'] is not None and snr['upper'] is not None and same_position(lower, upper):
        return DUAL
    if best > NOISE_CEILING_SNR:
        return SINGLE
    return CANDIDATE


def session_ceiling(ctx, field_rows):
    """This session's own noise ceiling: the deepest negative peak (in sigma)
    among the science images of fields without a dual-band detection, with
    the image it came from and how many images were searched"""
    dual = set()
    for row in field_rows:
        if row['class'] == DUAL:
            dual.add(row['field'])
    deepest = None
    searched = 0
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or field in dual:
            continue
        for subband, src in subbands.items():
            if src.get('neg_peak_snr') is None:
                continue
            searched += 1
            if deepest is None or src['neg_peak_snr'] > deepest[0]:
                deepest = (src['neg_peak_snr'], field, subband)
    if deepest is None:
        return None
    return {'snr': round(deepest[0], 2), 'field': deepest[1], 'subband': deepest[2], 'images': searched,
            'in_use': NOISE_CEILING_SNR}


def band_flux(src, rows, counterpart):
    """(flux, error) of a split in Jy: the PyBDSF total of its brightest
    component, else the model flux of a cleaned split, else the limit when
    the other band fixed the position (returned as a negative error)"""
    fitted = [r for r in rows if r.get('total') is not None]
    if fitted:
        best = max(fitted, key=lambda r: r['fit_peak'])
        return best['total'], best['total_err']
    if src.get('flux_model') is not None:
        return src['flux_model'], src['rms']
    if counterpart and src.get('rms') is not None:
        return LIMIT_SIGMA * src['rms'], -1.0
    return None, None


def spectral_index(lower, upper, fl, el, fu, eu):
    """alpha between the subbands with its error, or a limit when one band
    only has one (note '<' or '>')"""
    if fl is None or fu is None or not lower or not upper:
        return None, None, ''
    ratio = np.log(upper['freq'] / lower['freq'])
    alpha = float(np.log(fu / fl) / ratio)
    if el is not None and el < 0:            # lower band is a limit: alpha is at least this
        return round(alpha, 2), None, '>'
    if eu is not None and eu < 0:
        return round(alpha, 2), None, '<'
    err = float(np.hypot(eu / fu, el / fl) / ratio)
    return round(alpha, 2), round(err, 2), ''


def field_row(ctx, field, subbands, fits):
    lower = subbands.get('lower')
    upper = subbands.get('upper')
    first = lower or upper
    info = ctx.field_info(field) or {}
    kind = classify(lower, upper)
    row = _row(FIELD_COLUMNS, {'session': ctx.session_code or ctx.session_id, 'field': field,
                               'pointing': info.get('pointing'), 'vlass': info.get('vlass'),
                               'class': kind, 'pc_ra': first['ra'], 'pc_dec': first['dec']})
    found = kind in FOUND
    best = None        # the band with the highest SNR fixes the position
    for src in (lower, upper):
        if src and src.get('peak_snr') is not None and (best is None or src['peak_snr'] > best['peak_snr']):
            best = src
    notes = []
    for name, src in (('lower', lower), ('upper', upper)):
        if not src:
            continue
        row[f'{name}_n_ant'] = src.get('n_ant')
        if src.get('skipped'):
            notes.append(f'{name}: {src["skipped"]}')
            continue
        if src.get('peak_snr') is None:
            continue
        row[f'{name}_peak_snr'] = round(src['peak_snr'], 1)
        row[f'{name}_rms'] = src['rms']
        row[f'{name}_peak'] = src['peak']
        if found and src is not best and not same_position(best, src):
            # its brightest pixel is somewhere else: nothing was seen at the position
            flux, err = LIMIT_SIGMA * src['rms'], -1.0
            notes.append(f'{name}: peak elsewhere, flux is a limit')
        else:
            flux, err = band_flux(src, fits.get(name, []), found)
        row[f'{name}_flux'] = flux
        row[f'{name}_flux_err'] = err
    offset = band_offset(lower, upper)
    if found and offset is not None:
        row['sep_majors'] = round(offset[0], 2)
        row['sep_minors'] = round(offset[1], 2)
        row['bands_agree'] = same_position(lower, upper)
    if best is not None and found:
        row['ra'], row['dec'] = peak_position(best)
        row['offset_mas'] = best['offset_mas']
        # the beam's long axis over twice the SNR: the uncertain direction
        row['pos_err_mas'] = round(best['beam'][1] / (2 * best['peak_snr']), 2)
        row['beam_pa'] = best['beam'][2]
    if found:
        row['alpha'], row['alpha_err'], row['alpha_note'] = spectral_index(
            lower, upper, row['lower_flux'], row['lower_flux_err'], row['upper_flux'], row['upper_flux_err'])
    row['note'] = '; '.join(notes)
    return row


def cluster(ctx, rows):
    """Candidate ids for science phase centers within CLUSTER_ARCSEC of each
    other (the same VLASS source correlated in two pointings); the field with
    the highest peak SNR is primary"""
    centers = []
    for row in rows:
        dec = np.radians(row['pc_dec'])
        placed = False
        for i, (ra0, dec0, members) in enumerate(centers):
            sep = np.hypot((row['pc_ra'] - ra0) * np.cos(dec), row['pc_dec'] - dec0) * 3600
            if sep <= CLUSTER_ARCSEC:
                members.append(row)
                placed = True
                break
        if not placed:
            centers.append((row['pc_ra'], row['pc_dec'], [row]))
    for n, (ra0, dec0, members) in enumerate(centers, start=1):
        best = max(members, key=lambda r: max(r['lower_peak_snr'] or 0, r['upper_peak_snr'] or 0))
        for row in members:
            row['candidate_id'] = f'C{n:03d}'
            row['is_primary'] = row is best


def calibrator_rows(ctx):
    rows = []
    for field, subbands in ctx.sources.items():
        if ctx.is_science(field):
            continue
        for subband, src in subbands.items():
            row = _row(CAL_COLUMNS, {'session': ctx.session_code or ctx.session_id, 'field': field,
                                     'subband': subband, 'role': ctx.role(field),
                                     'n_ant': src.get('n_ant'), 'flagged': src['flagged'],
                                     'flux_center': src.get('flux_center')})
            if src.get('cleaned'):
                row.update(flux_model=src['flux_model'], resid_rms=src['resid_rms'],
                           offset_mas=src['offset_mas'], niter_done=src['niter_done'],
                           clean_ok=src['clean_ok'])
                if src.get('flux_center'):
                    row['model_over_center'] = round(src['flux_model'] / src['flux_center'], 3)
                if src['resid_rms']:
                    row['dynamic_range'] = round(src['flux_model'] / src['resid_rms'], 1)
            rows.append(row)
    return rows


# ----------------------------------------------------------------------
# outputs
def write_csv(path, columns, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def write_table(ctx, field_rows, suffix):
    """imaging_summary.txt: one line per imaged split, science and calibrators"""
    kinds = {row['field']: row['class'] for row in field_rows}
    lines = [f'{"field":10} {"sb":5} {"role":9} {"ant":>3} {"flag":>5} {"pred":>5} {"rms":>5} '
             f'{"ratio":>5} {"peak":>7} {"snr":>5} {"neg":>5} {"offset":>6}  state',
             f'{"":10} {"":5} {"":9} {"":>3} {"":>5} {"uJy":>5} {"uJy":>5} {"":>5} {"mJy":>7} '
             f'{"":>5} {"":>5} {"mas":>6}']
    for field, subbands in ctx.sources.items():
        if not ctx.wanted(field):
            continue
        for subband, src in subbands.items():
            role = ctx.role(field) or '?'
            if src.get('skipped'):
                lines.append(f'{field:10} {subband:5} {role:9} {src.get("n_ant", 0):3d} '
                             f'{src["flagged"]:5.0%} {"":>5} {"":>5} {"":>5} {"":>7} {"":>5} {"":>5} '
                             f'{"":>6}  skipped: {src["skipped"]}')
                continue
            if src.get('peak_snr') is None:
                continue
            state = kinds.get(field, 'cal') if ctx.is_science(field) else 'cal'
            if src.get('cleaned'):
                state += ', cleaned' if src.get('clean_ok') else ', clean failed'
            pred = src.get('rms_natural')
            lines.append(f'{field:10} {subband:5} {role:9} {src["n_ant"]:3d} {src["flagged"]:5.0%} '
                         f'{(pred or 0) * 1e6:5.0f} {src["rms"] * 1e6:5.0f} '
                         f'{(src["rms_ratio"] or 0):5.2f} {src["peak"] * 1e3:7.2f} {src["peak_snr"]:5.1f} '
                         f'{src["neg_peak_snr"]:5.1f} {src["offset_mas"]:6.0f}  {state}')
    with open(ctx.path(layout.CATALOG, f'imaging_summary{suffix}.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


SHEET_MARGIN = 1.15       # a detections-sheet panel reaches this far past the match ellipse


def sheet_row(ctx, field, subbands, kind):
    """One row of the detections sheet: the subbands of a field around the
    peak of the one with the highest SNR, with the field's class"""
    imaged = {}
    for subband, src in subbands.items():
        if src.get('peak_snr') is not None:
            imaged[subband] = src
    best = max(imaged, key=lambda sb: imaged[sb]['peak_snr'])
    center = imaged[best]['peak_offset_mas']
    bands = []
    for subband in ctx.config.subbands:
        src = imaged.get(subband)
        if src is None:
            bands.append({'label': f'{subband}: not imaged'})
            continue
        label = f'{subband}: {src["peak"] * 1e3:.2f} mJy, {src["peak_snr"]:.1f} sigma\n'
        if subband == best:
            label += f'{src["offset_mas"]:.0f} mas from the phase center'
        else:
            apart = np.hypot(src['peak_offset_mas'][0] - center[0], src['peak_offset_mas'][1] - center[1])
            label += f'{apart:.0f} mas from the {best} peak'
        band = {'label': label, 'peak': src['peak_offset_mas'], 'beam': src['beam']}
        if src.get('fits'):
            half_image = src['imsize'] // 2
            band.update(fits=ctx.path(src['fits']), cell=src['cell'],
                        origin=(half_image - src['cutout_blc'][0], half_image - src['cutout_blc'][1]))
        else:
            band['label'] += ', not cleaned'
        bands.append(band)
    minor, major, pa = max((src['beam'] for src in imaged.values()), key=lambda beam: beam[1])
    return {'field': field, 'class': kind, 'of': best, 'center': center, 'bands': bands,
            'tolerance': (MATCH_MAJORS * major, MATCH_MINORS * minor, pa),
            'half': SHEET_MARGIN * MATCH_MAJORS * major}


def make_plots(ctx, field_rows, suffix):
    os.makedirs(ctx.path(layout.PLOTS), exist_ok=True)
    session = ctx.session_code or ctx.session_id
    kinds = {row['field']: row['class'] for row in field_rows}
    rows = []
    points = []
    peaks = []
    offsets = []
    pos, neg = [], []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        kind = kinds.get(field, NONE)
        if kind in FOUND:
            rows.append(sheet_row(ctx, field, subbands, kind))
        offset = band_offset(subbands.get('lower'), subbands.get('upper'))
        if offset is not None:
            offsets.append((field, kind, offset[0], offset[1]))
        for subband, src in subbands.items():
            if src.get('peak_snr') is None:
                continue
            pos.append(src['peak_snr'])
            neg.append(src['neg_peak_snr'])
            peaks.append((field, subband, src['peak_offset_mas'][0], src['peak_offset_mas'][1],
                          src['peak_snr'], kind, src['box_arcsec']))
            if src.get('rms_natural'):
                points.append((field, subband, src['rms_natural'], src['rms'], kind))
    plots.detections_sheet(rows, ctx.path(layout.plot(f'detections{suffix}', 'catalog')), FOUND,
                           match=f'match ellipse: {MATCH_MAJORS:g} majors along the beam, {MATCH_MINORS:g} minors across',
                           title=f'{session}: detections by class')
    plots.band_offsets(offsets, ctx.path(layout.plot(f'band_offsets{suffix}', 'catalog')), MATCH_MAJORS, MATCH_MINORS,
                       title=f'{session}: how far apart the two subbands put their brightest pixel, in beam axes')
    plots.peak_positions(peaks, ctx.path(layout.plot(f'peak_positions{suffix}', 'catalog')),
                         title=f'{session}: brightest pixel of every science image in its search box')
    plots.rms_check(points, ctx.path(layout.plot(f'rms_check{suffix}', 'catalog')),
                    title=f'{session}: dirty-image rms against the prediction from the visibilities')
    plots.snr_hist(pos, neg, ctx.path(layout.plot(f'snr_hist{suffix}', 'catalog')), CLEAN_SNR, DETECT_SNR,
                   title=f'{session}: brightest and most negative pixel of every science image')
