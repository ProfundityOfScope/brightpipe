"""
The session's tables from the imaged splits: one row per science split
(PyBDSF components where imaging cleaned something, the limit otherwise),
one row per source with its class and its two subbands (a field has one
source, sometimes two, or none: then one row for the field), candidates
clustered across pointings, a calibrator quality table, a printed table of
every image, and the summary plots. PyBDSF is optional; without it the rows
carry imaging's numbers.
"""

REQUIRES = ('imaging',)   # steps that must be complete first
NOISE_CEILING_SNR = 6.22  # the deepest negative peak among the images of fields without a dual-band detection.
                          # BB435O alone (2026-12-08): replace with the value over all sessions. Every run
                          # prints the session's own measurement (session_ceiling) beside it.
CLUSTER_ARCSEC = 1.0      # phase centers closer than this are one candidate
LIMIT_SIGMA = 6.0         # flux limit of a band with nothing counted at the position: the detection threshold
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
from .imaging import CLEAN_SNR, DETECT_SNR, MATCH_MAJORS, MATCH_MINORS, MATCH_SNR
from .imaging import beam_offsets, larger_beam, band_offset
from ..classes import DUAL, SINGLE, CANDIDATE, NONE, NO_DATA, FOUND, better

SPLIT_COLUMNS = [
    'session', 'field', 'subband', 'freq_hz', 'pc_ra', 'pc_dec', 'n_ant', 'flagged',
    'rms', 'rms_pred', 'peak', 'peak_snr', 'neg_peak_snr', 'peak_ra', 'peak_dec',
    'offset_mas', 'detected', 'flux_limit', 'source', 'fitted_at', 'n_src', 'src_idx', 'ra', 'dec', 'ra_err',
    'dec_err', 'fit_peak', 'fit_peak_err', 'total', 'total_err', 'deconv_maj',
    'deconv_min', 'deconv_pa', 'note']
FIELD_COLUMNS = [
    'session', 'field', 'source', 'pointing', 'vlass', 'candidate_id', 'is_primary', 'class',
    'pc_ra', 'pc_dec', 'ra', 'dec', 'offset_mas', 'pos_err_mas', 'beam_pa',
    'lower_peak_snr', 'lower_rms', 'lower_peak', 'lower_flux', 'lower_flux_err',
    'upper_peak_snr', 'upper_rms', 'upper_peak', 'upper_flux', 'upper_flux_err',
    'alpha', 'alpha_err', 'alpha_note', 'home', 'match_snr', 'match_neg_snr', 'sep_majors', 'sep_minors',
    'lower_n_ant', 'upper_n_ant', 'note']
CAL_COLUMNS = [
    'session', 'field', 'subband', 'role', 'n_ant', 'flagged', 'flux_center', 'flux_model',
    'model_over_center', 'resid_rms', 'dynamic_range', 'offset_mas', 'niter_done', 'clean_ok']


def run(ctx):
    suffix = '.subset' if ctx.field_subset else ''
    os.makedirs(ctx.path(layout.CATALOG), exist_ok=True)
    check_sources(ctx)
    split_rows = []
    field_rows = []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        sources = ctx.detections[field]
        fits = {}
        for subband, src in subbands.items():
            rows = split_rows_for(ctx, src, sources)
            split_rows.extend(rows)
            fits[subband] = rows
        field_rows.extend(field_rows_for(ctx, field, subbands, sources, fits))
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
    fields = set()
    doubles = []
    for row in field_rows:
        classes[row['class']] = classes.get(row['class'], 0) + 1
        fields.add(row['field'])
        if row['source'] == 2:
            doubles.append(row['field'])
    print(f"[catalog] {len(fields)} science fields: "
          + ', '.join(f'{n} {c}' for c, n in sorted(classes.items()))
          + f"; {len(split_rows)} split rows, {len(cal_rows)} calibrator rows -> {layout.CATALOG}/")
    if doubles:
        print(f"[catalog] two sources in {len(doubles)} field(s), worth a look by eye: {', '.join(doubles)}")
    measured = session_ceiling(ctx, field_rows)
    if measured:
        print(f"[catalog] noise ceiling in use {NOISE_CEILING_SNR} sigma; this session measures {measured['snr']} "
              f"({measured['field']} {measured['subband']}, {measured['images']} images)")
    chance = ellipse_control(field_rows)
    if chance:
        print(f"[catalog] inside the match ellipse the other band counts from {MATCH_SNR:g} sigma; around the noise "
              f"peaks of {chance['fields']} fields without a detection it reaches {chance['snr']} at most ({chance['field']})")


def check_sources(ctx):
    """Raise when a science field was imaged before imaging searched both
    bands for sources: the catalog is built from that search"""
    for field in ctx.sources:
        if ctx.is_science(field) and ctx.wanted(field) and field not in (ctx.detections or {}):
            raise RuntimeError(f'[catalog] {field} was imaged before the two-band source search existed; '
                               f'rerun with -f imaging')


def ellipse_control(field_rows):
    """The chance rate of the look inside the match ellipse, measured: in the
    fields without a detection the ellipse sits around a noise peak, so what
    the other band has inside it is chance. The highest of them, in sigma."""
    highest = None
    searched = 0
    for row in field_rows:
        if row['class'] != NONE or row['match_snr'] is None:
            continue
        searched += 1
        if highest is None or row['match_snr'] > highest[0]:
            highest = (row['match_snr'], row['field'])
    if highest is None:
        return None
    return {'snr': highest[0], 'field': highest[1], 'fields': searched}


# ----------------------------------------------------------------------
# per split
def _row(columns, base, **values):
    """A row with every column present, unset ones None"""
    row = dict.fromkeys(columns)
    row.update(base)
    row.update(values)
    return row


def peak_position(src, offset_mas):
    """RA, Dec (deg) of a pixel of a split from its offset (mas east, north)
    to the phase center"""
    east, north = offset_mas
    dec = src['dec'] + north / 3.6e6
    ra = src['ra'] + east / 3.6e6 / np.cos(np.radians(src['dec']))
    return float(ra % 360), float(dec)


def split_rows_for(ctx, src, sources):
    """The catalog rows of one science split: the PyBDSF components at its
    own brightest pixel and, when a second source was found in it inside the
    other band's ellipse, at that pixel; one bare row when nothing was fitted"""
    base = {'session': ctx.session_code or ctx.session_id, 'field': src['field'],
            'subband': src['subband'], 'freq_hz': src['freq'], 'pc_ra': src['ra'],
            'pc_dec': src['dec'], 'n_ant': src.get('n_ant'), 'flagged': src['flagged'],
            'rms_pred': src.get('rms_natural')}
    if src.get('skipped') or src.get('peak_snr') is None:
        return [_row(SPLIT_COLUMNS, base, note=src.get('skipped') or 'not imaged')]
    ra, dec = peak_position(src, src['peak_offset_mas'])
    base.update(rms=src['rms'], peak=src['peak'], peak_snr=src['peak_snr'],
                neg_peak_snr=src['neg_peak_snr'], peak_ra=ra, peak_dec=dec,
                offset_mas=src['offset_mas'], detected=src['peak_snr'] >= DETECT_SNR,
                flux_limit=LIMIT_SIGMA * src['rms'])
    rows = []
    own_of = None                 # the source this split's own peak belongs to, if any
    for number, source in enumerate(sources, start=1):
        seen = source['bands'].get(src['subband'])
        if seen is None:
            continue
        if seen['own']:
            own_of = number
        elif seen.get('fits'):
            rows.extend(fit(ctx, src, dict(base, source=number, fitted_at='ellipse'), seen['fits'],
                            seen['pixel'], seen['cutout_blc'], f'{src["image_prefix"]}_match_srl.csv'))
    if src.get('fits'):
        rows = fit(ctx, src, dict(base, source=own_of, fitted_at='peak'), src['fits'], src['peak_pixel'],
                   src['cutout_blc'], f'{src["image_prefix"]}_srl.csv') + rows
    if not rows:                  # nothing was cleaned, so there is nothing to fit
        rows = [_row(SPLIT_COLUMNS, base, source=own_of, n_src=0)]
    return rows


def fit(ctx, src, base, fits_rel, pixel, cutout_blc, srl_rel):
    """PyBDSF inside FIT_BOX_MAJORS beam majors of a cleaned pixel, rms fixed,
    every component the size of the restoring beam (the measured beam): the
    survey's sources are points, and a free size along the ridge is
    unconstrained"""
    field, subband = src['field'], src['subband']
    if bdsf is None:
        return [_row(SPLIT_COLUMNS, base, note='PyBDSF not installed')]
    x = pixel[0] - cutout_blc[0]      # the cleaned pixel inside the cutout FITS
    y = pixel[1] - cutout_blc[1]
    half = int(round(FIT_BOX_MAJORS * src['beam'][1] / src['cell']))
    box = (max(x - half, 0), x + half, max(y - half, 0), y + half)
    try:
        img = bdsf.process_image(ctx.path(fits_rel), thresh_isl=THRESH_ISL, thresh_pix=THRESH_PIX,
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
    img.write_catalog(outfile=ctx.path(srl_rel), format='csv', catalog_type='srl', clobber=True)
    if base['fitted_at'] == 'peak':
        src['srl'] = srl_rel
    rows = []
    for i, found in enumerate(img.sources):
        ra, dec = found.posn_sky_centroid
        rows.append(_row(SPLIT_COLUMNS, base, src_idx=i, ra=float(ra), dec=float(dec),
                         ra_err=float(found.posn_sky_centroidE[0]), dec_err=float(found.posn_sky_centroidE[1]),
                         fit_peak=float(found.peak_flux_max), fit_peak_err=float(found.peak_flux_maxE),
                         total=float(found.total_flux), total_err=float(found.total_fluxE),
                         deconv_maj=float(found.deconv_size_sky[0]), deconv_min=float(found.deconv_size_sky[1]),
                         deconv_pa=float(found.deconv_size_sky[2])))
    return rows


# ----------------------------------------------------------------------
# per source
def counted(source, band):
    """True when ``band`` counts toward a source: its home band, or another
    band that reaches MATCH_SNR inside the match ellipse"""
    seen = source['bands'].get(band)
    if seen is None:
        return False
    return band == source['home'] or seen['snr'] >= MATCH_SNR


def classify(source):
    """The class of a source from imaging's record of it. DETECT_SNR in the
    search box of its home band is needed for any of the three found
    classes: dual-band when the other band reaches MATCH_SNR inside the
    match ellipse around it, else single-band, a detection above
    NOISE_CEILING_SNR and a candidate below. The rule in a sentence for the
    paper is at imaging.DETECT_SNR."""
    home = source['bands'][source['home']]
    if home['snr'] < DETECT_SNR:
        return NONE
    for band in source['bands']:
        if band != source['home'] and counted(source, band):
            return DUAL
    if home['snr'] > NOISE_CEILING_SNR:
        return SINGLE
    return CANDIDATE


def unimaged_class(subbands):
    """The class of a field where no subband was imaged: 'no data' when every
    one was skipped for want of antennas, 'none' for a duplicate phase center"""
    present = 0
    short = 0
    for src in subbands.values():
        if src:
            present += 1
            if src.get('skipped') and not src.get('duplicate_of'):
                short += 1
    if present and short == present:
        return NO_DATA
    return NONE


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


def at_pixel(seen, src, row):
    """True when a PyBDSF component lies within one beam (its FWHM axes) of
    the pixel a band's measurement was taken at"""
    ra, dec = peak_position(src, seen['offset_mas'])
    east = (row['ra'] - ra) * np.cos(np.radians(dec)) * 3.6e6
    north = (row['dec'] - dec) * 3.6e6
    along, across = beam_offsets(east, north, src['beam'])
    return along ** 2 + across ** 2 <= 1.0


def band_flux(seen, src, rows, counterpart):
    """(flux, error) of one band of a source in Jy: the PyBDSF total of the
    brightest component within a beam of its pixel (the fit box is wider and
    can hold something else), else the model flux of the clean, else the
    limit when the other band fixed the position (returned as a negative
    error)"""
    best = None
    for row in rows:
        if row.get('total') is None or not at_pixel(seen, src, row):
            continue
        if best is None or row['fit_peak'] > best['fit_peak']:
            best = row
    if best is not None:
        return best['total'], best['total_err']
    if seen.get('flux_model') is not None:
        return seen['flux_model'], src['rms']
    if counterpart:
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


def field_rows_for(ctx, field, subbands, sources, fits):
    """The rows of one science field: one per source imaging recorded (its
    detections, or the brightest noise peak of a field without one), or a
    single bare row when no subband was imaged"""
    info = ctx.field_info(field) or {}
    first = None
    notes = []
    for name, src in subbands.items():
        if src and first is None:
            first = src
        if src and src.get('skipped'):
            notes.append(f'{name}: {src["skipped"]}')
    base = {'session': ctx.session_code or ctx.session_id, 'field': field, 'pointing': info.get('pointing'),
            'vlass': info.get('vlass'), 'pc_ra': first['ra'], 'pc_dec': first['dec']}
    for name, src in subbands.items():
        if src:
            base[f'{name}_n_ant'] = src.get('n_ant')
    if not sources:
        return [_row(FIELD_COLUMNS, base, source=1, note='; '.join(notes), **{'class': unimaged_class(subbands)})]
    rows = []
    for number, source in enumerate(sources, start=1):
        kind = classify(source)
        found = kind in FOUND
        home = source['home']
        row = _row(FIELD_COLUMNS, base, source=number, home=home, **{'class': kind})
        said = list(notes)
        for name, seen in source['bands'].items():
            src = subbands[name]
            row[f'{name}_peak_snr'] = round(seen['snr'], 1)
            row[f'{name}_rms'] = src['rms']
            row[f'{name}_peak'] = seen['peak']
            if name != home:
                row['match_snr'] = round(seen['snr'], 2)
                if seen['neg_snr'] is not None:
                    row['match_neg_snr'] = round(seen['neg_snr'], 2)
                east = seen['offset_mas'][0] - source['bands'][home]['offset_mas'][0]
                north = seen['offset_mas'][1] - source['bands'][home]['offset_mas'][1]
                along, across = beam_offsets(east, north, larger_beam(src, subbands[home])['beam'])
                row['sep_majors'] = round(float(along), 2)
                row['sep_minors'] = round(float(across), 2)
            if found and not counted(source, name):
                # nothing counted inside the ellipse: a limit, not the flux of whatever is brightest there
                flux, err = LIMIT_SIGMA * src['rms'], -1.0
                said.append(f'{name}: under {MATCH_SNR:g} sigma inside the ellipse, flux is a limit')
            else:
                at = 'peak' if seen['own'] else 'ellipse'
                mine = [r for r in fits.get(name, []) if r.get('fitted_at') == at]
                flux, err = band_flux(seen, src, mine, found)
            row[f'{name}_flux'] = flux
            row[f'{name}_flux_err'] = err
        if found:
            at_home = source['bands'][home]
            row['ra'], row['dec'] = peak_position(subbands[home], at_home['offset_mas'])
            row['offset_mas'] = round(float(np.hypot(at_home['offset_mas'][0], at_home['offset_mas'][1])), 2)
            # the beam's long axis over twice the SNR: the uncertain direction
            row['pos_err_mas'] = round(subbands[home]['beam'][1] / (2 * at_home['snr']), 2)
            row['beam_pa'] = subbands[home]['beam'][2]
            row['alpha'], row['alpha_err'], row['alpha_note'] = spectral_index(
                subbands.get('lower'), subbands.get('upper'), row['lower_flux'], row['lower_flux_err'],
                row['upper_flux'], row['upper_flux_err'])
            if len(sources) > 1:
                said.append(f'one of {len(sources)} sources in this field')
        row['note'] = '; '.join(said)
        rows.append(row)
    return rows


def field_classes(field_rows):
    """{field: class}, a field with two sources carrying the better class"""
    kinds = {}
    for row in field_rows:
        kinds[row['field']] = better(kinds.get(row['field']), row['class'])
    return kinds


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
    kinds = field_classes(field_rows)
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


def sheet_row(ctx, field, subbands, source, name, kind):
    """One block of the detections sheet: the subbands of a field around one
    source, centered on its home band's peak. Each band shows what it has
    there, ringed when it counts."""
    home = source['home']
    center = source['bands'][home]['offset_mas']
    beams = []
    bands = []
    for subband in ctx.config.subbands:
        seen = source['bands'].get(subband)
        if seen is None:
            bands.append({'label': f'{subband}: not imaged'})
            continue
        src = subbands[subband]
        beams.append(src['beam'])
        label = f'{subband}: {seen["peak"] * 1e3:.2f} mJy, {seen["snr"]:.1f} sigma\n'
        ring = seen['offset_mas']
        if subband == home:
            label += f'{np.hypot(center[0], center[1]):.0f} mas from the phase center'
        elif counted(source, subband):
            label += f'{np.hypot(ring[0] - center[0], ring[1] - center[1]):.0f} mas from the {home} peak'
        else:
            label += f'not counted: under {MATCH_SNR:g} sigma'
            ring = None
        band = {'label': label, 'peak': ring, 'beam': src['beam']}
        # the cutout of this source in this band, else the band's own cutout if it reaches here
        fits, blc = seen.get('fits'), seen.get('cutout_blc')
        if not fits:
            fits, blc = src.get('fits'), src.get('cutout_blc')
        if fits:
            half_image = src['imsize'] // 2
            band.update(fits=ctx.path(fits), cell=src['cell'], origin=(half_image - blc[0], half_image - blc[1]))
        else:
            band['blank'] = f'under {CLEAN_SNR:g} sigma:\nno image kept'
        bands.append(band)
    minor, major, pa = max(beams, key=lambda beam: beam[1])
    return {'field': name, 'class': kind, 'center': center, 'bands': bands,
            'tolerance': (MATCH_MAJORS * major, MATCH_MINORS * minor, pa),
            'half': SHEET_MARGIN * MATCH_MAJORS * major}


def make_plots(ctx, field_rows, suffix):
    os.makedirs(ctx.path(layout.PLOTS), exist_ok=True)
    session = ctx.session_code or ctx.session_id
    kinds = field_classes(field_rows)
    rows = []
    for row in field_rows:
        if row['class'] not in FOUND:
            continue
        sources = ctx.detections[row['field']]
        name = row['field']
        if len(sources) > 1:
            name += f" ({row['source']})"
        rows.append(sheet_row(ctx, row['field'], ctx.sources[row['field']], sources[row['source'] - 1], name,
                              row['class']))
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
                           match=f'match ellipse: {MATCH_MAJORS:g} majors along the beam, {MATCH_MINORS:g} minors across, '
                                 f'around a detection; the other band counts from {MATCH_SNR:g} sigma inside',
                           title=f'{session}: detections by class')
    plots.band_offsets(offsets, ctx.path(layout.plot(f'band_offsets{suffix}', 'catalog')), MATCH_MAJORS, MATCH_MINORS,
                       title=f'{session}: how far apart the two subbands put their brightest pixel, in beam axes')
    plots.peak_positions(peaks, ctx.path(layout.plot(f'peak_positions{suffix}', 'catalog')),
                         title=f'{session}: brightest pixel of every science image in its search box')
    plots.rms_check(points, ctx.path(layout.plot(f'rms_check{suffix}', 'catalog')),
                    title=f'{session}: dirty-image rms against the prediction from the visibilities')
    plots.snr_hist(pos, neg, ctx.path(layout.plot(f'snr_hist{suffix}', 'catalog')), CLEAN_SNR, DETECT_SNR,
                   title=f'{session}: brightest and most negative pixel of every science image')
