"""
The session's tables from the imaged splits: one row per science split
(PyBDSF components where imaging cleaned something, the limit otherwise;
they describe the cleaned image and no flux of a source is taken from them),
one row per science field with its class and its two subbands (a field has
one source or none), candidates clustered across pointings, a calibrator quality table, a printed table of
every image, and the summary plots. PyBDSF is optional; without it the
split rows carry imaging's numbers. The flux of a source is that of its
point source fitted to its visibilities (band_flux).

Two kinds of number, kept apart. What an image shows (rms, peak, peak_snr and
every column of catalog.ecsv) is as observed; peak_snr, the brightest pixel
over the dirty-image rms, is the statistic every decision is made on. What
is reported of a source in catalog_fields.ecsv is taken further: the snr of a
band that counts is its peak over the residual rms (the dirty rms holds the
source's own sidelobes), its flux comes from a fit to the visibilities with
the dirty rms as its error, and flux, error and limit are divided by the primary-beam gain of the phase center
(``<band>_pb``; the model and its origin are at schedule.PB_DIAMETER_M).
"""

REQUIRES = ('imaging',)   # steps that must be complete first
NOISE_CEILING_SNR = 6.11  # the deepest negative peak among the images of fields with nothing found: an image
                          # that holds a source has its sidelobes, which go negative too, so it says nothing
                          # about noise. BB435O alone (2026-12-09): replace with the value over all sessions.
                          # Every run prints the session's own measurement (session_ceiling) beside it.
CLUSTER_ARCSEC = 1.0      # phase centers closer than this are one candidate
FIT_FAR_BEAMS = 0.5       # a free fit that ends farther than this from the source, in beam widths along and across
                          # the beam, has left its peak: the position is then held (Seth chose the free fit,
                          # 2026-12-14; the cut is a guard, the fits of BB435A and BB435O moved 0.2 mas at the median)
LIMIT_SIGMA = 6.0         # flux limit of a band with nothing counted at the position: the detection threshold
FIT_BOX_MAJORS = 2        # half-size of the PyBDSF box around the peak, in beam major axes (the restored blob)
THRESH_PIX = 5.0          # PyBDSF pixel and island thresholds, in the fixed rms
THRESH_ISL = 3.0
FLAG_MAXSIZE_FWHM = 0.2   # PyBDSF drops a Gaussian whose ellipse at this fraction of its FWHM leaves the
                          # island; the beam's FWHM spans several comb teeth, so the default 0.5 drops every fit

import os
import numpy as np
try:
    import bdsf
except ImportError:       # optional
    bdsf = None

from .. import layout, plots, schedule, tables, uvfit
from .imaging import CLEAN_SNR, DETECT_SNR, BAND_SNR, OWN_PEAK_FRACTION, JOINT
from .imaging import beam_offsets, band_offset, counted
from ..classes import DUAL, SINGLE, CANDIDATE, NONE, NO_DATA, FOUND

# The three tables of catalog/, each column as (name, type, unit, what it holds); tables.write puts
# the unit and the text into the file's header. Positions are ICRS.

# catalog.ecsv: a row per PyBDSF source of a cleaned science split, one bare row for a split without any.
# Everything here is as observed: no primary beam is taken out.
SPLIT_TABLE = [
    ('session', str, None, 'session code'),
    ('field', str, None, 'phase center'),
    ('subband', str, None, 'lower or upper'),
    ('freq_hz', float, 'Hz', 'mean frequency of the subband'),
    ('pc_ra', float, 'deg', 'phase center, right ascension'),
    ('pc_dec', float, 'deg', 'phase center, declination'),
    ('off_axis_arcmin', float, 'arcmin', 'offset of the phase center from its pointing center'),
    ('pb', float, None, 'primary-beam power at the phase center, 1 on axis (Airy pattern of a 25 m dish)'),
    ('n_ant', int, None, 'antennas with at least a quarter of their data unflagged'),
    ('flagged', float, None, 'flagged fraction of the data of the split'),
    ('rms', float, 'Jy/beam', 'robust rms of the dirty image (1.4826 x MAD), the source included'),
    ('resid_rms', float, 'Jy/beam', 'rms of the residual image; blank when the split was not cleaned'),
    ('rms_pred', float, 'Jy/beam', 'rms predicted from the visibilities for natural weights'),
    ('peak', float, 'Jy/beam', 'brightest pixel of the search box in the dirty image'),
    ('detect_snr', float, None, 'peak over rms: the detection statistic'),
    ('neg_peak_snr', float, None, 'depth of the most negative pixel of the dirty image, over rms'),
    ('peak_ra', float, 'deg', 'position of the brightest pixel, right ascension'),
    ('peak_dec', float, 'deg', 'position of the brightest pixel, declination'),
    ('peak_offset_mas', float, 'mas', 'distance of the brightest pixel from the phase center'),
    ('detected', bool, None, 'detect_snr reaches the detection threshold (imaging.DETECT_SNR)'),
    ('flux_limit', float, 'Jy/beam', 'the limit of this image: catalog.LIMIT_SIGMA times rms'),
    ('fitted_at', str, None, "where the split was cleaned and fitted: 'peak', its own brightest pixel, or 'source', "
                             "the pixel of the field's source"),
    ('n_src', int, None, 'PyBDSF sources in the fit box; 0 when nothing was fitted'),
    ('src_idx', int, None, 'number of this source among them'),
    ('ra', float, 'deg', 'fitted centroid, right ascension'),
    ('dec', float, 'deg', 'fitted centroid, declination'),
    ('ra_err', float, 'deg', 'PyBDSF error of the centroid in right ascension'),
    ('dec_err', float, 'deg', 'PyBDSF error of the centroid in declination'),
    ('fit_peak', float, 'Jy/beam', 'fitted peak'),
    ('fit_peak_err', float, 'Jy/beam', 'its PyBDSF error'),
    ('total', float, 'Jy', 'fitted total flux; every Gaussian has the size of the beam'),
    ('total_err', float, 'Jy', 'its PyBDSF error'),
    ('deconv_maj', float, 'deg', 'deconvolved major axis (zero: the size is fixed to the beam)'),
    ('deconv_min', float, 'deg', 'deconvolved minor axis'),
    ('deconv_pa', float, 'deg', 'deconvolved position angle'),
    ('note', str, None, 'why a row is bare'),
]


def band_columns(band):
    """The columns one subband has in catalog_fields.ecsv"""
    return [
        (f'{band}_freq_hz', float, 'Hz', f'mean frequency of the {band} subband'),
        (f'{band}_pb', float, None, f'primary-beam power at the phase center in the {band} subband, 1 on axis'),
        (f'{band}_detect_snr', float, None, "this band's dirty image at the pixel of the source, over its rms: "
                                            'what decides whether the band counts toward the class'),
        (f'{band}_rms', float, 'Jy/beam', 'robust rms of the dirty image, the source included'),
        (f'{band}_peak', float, 'Jy/beam', 'that pixel in the dirty image, as observed'),
        (f'{band}_peak_fraction', float, None, "that pixel over the band's own brightest pixel of the search box: "
                                               'near 1 when the band peaks at the source'),
        (f'{band}_snr', float, None, 'peak over the rms of the residual image, for a band that counts toward the class: '
                                     'the SNR to quote'),
        (f'{band}_flux', float, 'Jy', 'flux of a point source fitted to the visibilities of the band (uvmodelfit, '
                                      'position free, started at the source), divided by the primary beam; where '
                                      f'{band}_is_limit is true, the upper limit: catalog.LIMIT_SIGMA times rms, '
                                      'divided by the primary beam'),
        (f'{band}_flux_err', float, 'Jy', 'error of the flux: the rms of the dirty image and the error of the primary '
                                          'beam, in quadrature; blank for a limit'),
        (f'{band}_fit_east_mas', float, 'mas', 'where the fit of this band ended, east of the source position; blank '
                                               'when the position was held or the flux is a limit'),
        (f'{band}_fit_north_mas', float, 'mas', 'the same, north of the source position'),
        (f'{band}_is_limit', bool, None, f'{band}_flux is an upper limit: the band does not count toward the class, '
                                         'or nothing was found in the field'),
        (f'{band}_is_lower_limit', bool, None, f'{band}_flux is a lower limit: at the source the band reads under '
                                               'imaging.OWN_PEAK_FRACTION of its own brightest pixel, which sits on a '
                                               'sidelobe elsewhere'),
    ]


# catalog_fields.ecsv: a row per science phase center, with its one source. Fluxes have the primary beam taken out.
FIELD_TABLE = [
    ('session', str, None, 'session code'),
    ('field', str, None, 'phase center'),
    ('pointing', str, None, 'pointing center it was observed in'),
    ('vlass', str, None, 'VLASS source the phase center was placed on'),
    ('off_axis_arcmin', float, 'arcmin', 'offset of the phase center from its pointing center'),
    ('candidate_id', str, None, 'phase centers within catalog.CLUSTER_ARCSEC of each other share one'),
    ('is_primary', bool, None, 'the phase center of its candidate_id with the highest detect_snr'),
    ('class', str, None, 'Dual-Band Detection, Single-Band Detection, Single-Band Candidate, none, or no data'),
    ('pc_ra', float, 'deg', 'phase center, right ascension'),
    ('pc_dec', float, 'deg', 'phase center, declination'),
    ('ra', float, 'deg', 'the source: brightest pixel of the joint image of both subbands (of the home band where found_in '
                         'names a subband), right ascension; blank when nothing was found'),
    ('dec', float, 'deg', 'the source, declination'),
    ('offset_mas', float, 'mas', 'distance of the source from the phase center'),
    ('beam_pa', float, 'deg', "position angle of the beam of the image the source was found in"),
] + band_columns('lower') + band_columns('upper') + [
    ('alpha', float, None, 'spectral index between the two subbands, flux proportional to frequency^alpha'),
    ('alpha_err', float, None, 'its error; blank when alpha is a limit'),
    ('alpha_note', str, None, "'<' or '>' when one band is an upper limit and alpha is an upper or lower limit; "
                              "'withheld' when a band is a lower limit"),
    ('found_in', str, None, "the image that reached the detection threshold: 'joint', both subbands together, or the "
                            'subband whose own image did while the joint image did not'),
    ('joint_snr', float, None, 'brightest pixel of the joint dirty image over its rms; blank with one subband imaged'),
    ('joint_rms', float, 'Jy/beam', 'robust rms of the joint dirty image'),
    ('joint_neg_snr', float, None, 'depth of the most negative pixel of the joint dirty image, over rms'),
    ('home', str, None, 'the subband with the higher detect_snr at the source; it always counts toward the class'),
    ('lower_n_ant', int, None, 'antennas with at least a quarter of their data unflagged, lower subband'),
    ('upper_n_ant', int, None, 'antennas with at least a quarter of their data unflagged, upper subband'),
    ('note', str, None, 'limits, skipped subbands, a second peak in the box, a primary beam too low for a flux'),
]

# calibrators.ecsv: a row per calibrator split, a quality check
CAL_TABLE = [
    ('session', str, None, 'session code'),
    ('field', str, None, 'calibrator'),
    ('subband', str, None, 'lower or upper'),
    ('role', str, None, 'amp_cal or phase_cal'),
    ('n_ant', int, None, 'antennas with at least a quarter of their data unflagged'),
    ('flagged', float, None, 'flagged fraction of the data of the split'),
    ('flux_center', float, 'Jy', 'flux at the phase center from the averaged visibilities'),
    ('flux_model', float, 'Jy', 'sum of the clean components'),
    ('model_over_center', float, None, 'flux_model over flux_center'),
    ('resid_rms', float, 'Jy/beam', 'rms of the residual image'),
    ('dynamic_range', float, None, 'flux_model over resid_rms'),
    ('peak_offset_mas', float, 'mas', 'distance of the brightest pixel from the phase center'),
    ('niter_done', int, None, 'clean iterations used'),
    ('clean_ok', bool, None, 'the residual peak is no higher than the dirty peak and the residual rms at most 1.1 times the dirty rms'),
]
SPLIT_COLUMNS = tables.names(SPLIT_TABLE)
FIELD_COLUMNS = tables.names(FIELD_TABLE)
CAL_COLUMNS = tables.names(CAL_TABLE)
TABLES = {'catalog': SPLIT_TABLE, 'catalog_fields': FIELD_TABLE, 'calibrators': CAL_TABLE}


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
    """Raise when a science field was imaged before its source came from the
    joint image (2026-12-11; before 2026-12-09 its record was a list): the
    catalog is built from imaging's record"""
    for field in ctx.sources:
        if not ctx.is_science(field) or not ctx.wanted(field):
            continue
        record = (ctx.detections or {}).get(field, [])
        if isinstance(record, list) or (record is not None and 'via' not in record):
            raise RuntimeError(f'[catalog] {field} was imaged before the joint image decided its source; '
                               'rerun with -f imaging')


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


def _row(columns, base, **values):
    """A row with every column present, unset ones None"""
    row = dict.fromkeys(columns)
    row.update(base)
    row.update(values)
    return row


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
        return [_row(SPLIT_COLUMNS, base, note=split.get('skipped') or 'not imaged')]
    ra, dec = peak_position(split, split['peak_offset_mas'])
    base.update(rms=split['rms'], peak=split['peak'], detect_snr=split['peak_snr'],
                neg_peak_snr=split['neg_peak_snr'], peak_ra=ra, peak_dec=dec,
                peak_offset_mas=split['offset_mas'], detected=split['peak_snr'] >= DETECT_SNR,
                flux_limit=LIMIT_SIGMA * split['rms'])
    if not split.get('fits'):       # nothing was cleaned, so there is nothing to fit
        return [_row(SPLIT_COLUMNS, base, n_src=0)]
    base['resid_rms'] = split.get('resid_rms')
    at = 'peak' if split['clean_pixel'] == split['peak_pixel'] else 'source'
    return fit(ctx, split, dict(base, fitted_at=at), split['fits'], split['clean_pixel'], split['cutout_blc'],
               f'{split["image_prefix"]}_srl.csv')


def fit(ctx, split, base, fits_rel, pixel, cutout_blc, srl_rel):
    """PyBDSF inside FIT_BOX_MAJORS beam majors of a cleaned pixel, rms fixed,
    every component the size of the restoring beam (the measured beam): the
    survey's sources are points, and a free size along the ridge is
    unconstrained. The noise it is given is the residual rms, which its
    errors follow; its island and pixel thresholds stay at THRESH_ISL and
    THRESH_PIX times the dirty rms, so what it fits does not depend on how
    much of the dirty rms was the source's own sidelobes."""
    field, subband = split['field'], split['subband']
    if bdsf is None:
        return [_row(SPLIT_COLUMNS, base, note='PyBDSF not installed')]
    x = pixel[0] - cutout_blc[0]      # the cleaned pixel inside the cutout FITS
    y = pixel[1] - cutout_blc[1]
    half = int(round(FIT_BOX_MAJORS * split['beam'][1] / split['cell']))
    box = (max(x - half, 0), x + half, max(y - half, 0), y + half)
    noise = split.get('resid_rms') or split['rms']
    dirty = split['rms'] / noise
    folder, name = os.path.split(ctx.path(fits_rel))
    here = os.getcwd()
    os.chdir(folder)            # PyBDSF writes the name it is given into its source list and its log: a bare name
    try:
        img = bdsf.process_image(name, thresh_isl=THRESH_ISL * dirty, thresh_pix=THRESH_PIX * dirty,
                                 mean_map='zero', rms_map=False, rms_value=noise,
                                 trim_box=box, fix_to_beam=True, flag_maxsize_fwhm=FLAG_MAXSIZE_FWHM,
                                 quiet=True)
        n_src = len(img.sources)
        if n_src:
            img.write_catalog(outfile=os.path.basename(srl_rel), format='csv', catalog_type='srl', clobber=True)
    except Exception as e:      # PyBDSF has died deep inside on some images
        note = f'bdsf {e.__class__.__name__}: {e}'
        print(f'[catalog] {field}/{subband}: {note}')
        return [_row(SPLIT_COLUMNS, base, note=note)]
    finally:
        log = name + '.pybdsf.log'      # PyBDSF appends to it on every run and writes the folder's full path into it
        if os.path.exists(log):
            os.remove(log)
        os.chdir(here)
    base['n_src'] = n_src
    if n_src == 0:
        return [_row(SPLIT_COLUMNS, base, note='no PyBDSF component in the box')]
    split['srl'] = srl_rel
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


def band_flux(ctx, seen, split):
    """(flux, error, offset, note) of one band of a found source: a point
    source fitted to the band's visibilities, flux and position free,
    started at the source with the value the dirty image has there. The
    error is the rms of the dirty image (the fit's own formal error is
    smaller than the scatter it leaves). The offset is where the fit ended,
    east and north of the source in mas. A fit that leaves its peak or
    fails is made again with the position held, and the note says so; when
    that fails too the flux is the limit (returned as a negative error)."""
    east, north = seen['offset_mas']
    vis = ctx.path(split['path'])
    start = max(seen['peak'], split['rms'])
    note = None
    got = uvfit.fit_point(vis, start, east, north, free=True)
    if got is not None and np.isfinite(got[0]) and got[0] > 0:
        along, across = beam_offsets(got[1] - east, got[2] - north, split['beam'])
        if along ** 2 + across ** 2 <= FIT_FAR_BEAMS ** 2:
            return got[0], split['rms'], (got[1] - east, got[2] - north), None
        moved = float(np.hypot(got[1] - east, got[2] - north))
        note = f'the free fit ended {moved:.1f} mas from the source, position held'
    else:
        note = 'the free fit failed, position held'
    got = uvfit.fit_point(vis, start, east, north, free=False)
    if got is not None and np.isfinite(got[0]) and got[0] > 0:
        return got[0], split['rms'], None, note
    return LIMIT_SIGMA * split['rms'], -1.0, None, f'no fit at the source, {LIMIT_SIGMA:g} sigma limit'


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
    return round(schedule.pb_gain(offset, split['freq']), 4)


def beam_corrected(flux, err, split):
    """(flux, error, note) of a band with the primary beam taken out: both
    divided by the gain at the phase center, and the beam's own error added
    in quadrature to a measured one. A limit (negative error) stays a limit.
    Under schedule.PB_MIN_GAIN there is no flux, and the note says so. The
    pattern and its error are explained at schedule.PB_DIAMETER_M."""
    gain = beam_gain(split)
    if flux is None or gain is None:
        return flux, err, None
    if gain < schedule.PB_MIN_GAIN:
        return None, None, f'primary beam {gain:.2f}, under {schedule.PB_MIN_GAIN:g}: no flux'
    if err is None or err < 0:
        return flux / gain, err, None
    beam = flux * schedule.pb_error(split['pointing_offset_arcmin'], split['freq'])
    return flux / gain, float(np.hypot(err, beam)) / gain, None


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
        return _row(FIELD_COLUMNS, base, note='; '.join(notes), **{'class': unimaged_class(subbands)})
    kind = classify(source)
    found = kind in FOUND
    home = source['home']
    at = source['bands'][home]['offset_mas']        # the source: every band was read at this one position
    joint = source.get('joint')
    row = _row(FIELD_COLUMNS, base, home=home, **{'class': kind})
    if joint:
        row['joint_snr'] = round(joint['snr'], 2)
        row['joint_rms'] = joint['rms']
        row['joint_neg_snr'] = round(joint['neg_snr'], 2)
    said = list(notes)
    low = []        # bands whose flux is a lower limit
    for name, seen in source['bands'].items():
        split = subbands[name]
        row[f'{name}_detect_snr'] = round(seen['snr'], 2)
        row[f'{name}_rms'] = split['rms']
        row[f'{name}_peak'] = seen['peak']
        row[f'{name}_peak_fraction'] = round(seen['own_fraction'], 2)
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
            flux, err, moved, fit_note = band_flux(ctx, seen, split)
            if fit_note:
                said.append(f'{name}: {fit_note}')
            if moved is not None:
                row[f'{name}_fit_east_mas'] = round(moved[0], 2)
                row[f'{name}_fit_north_mas'] = round(moved[1], 2)
            snr = band_snr(seen, split)
            if snr is not None:
                row[f'{name}_snr'] = round(snr, 1)
            if source['via'] == 'joint' and err >= 0 and seen['own_fraction'] < OWN_PEAK_FRACTION:
                # the band peaks on a sidelobe elsewhere: what it has at the source is less than the source
                low.append(name)
                said.append(f'{name}: {seen["own_fraction"]:.2f} of its own brightest pixel at the source, '
                            'its flux is a lower limit and no index is given')
        flux, err, beam_note = beam_corrected(flux, err, split)
        if beam_note:
            said.append(f'{name}: {beam_note}')
        row[f'{name}_flux'] = flux
        row[f'{name}_flux_err'] = err
        if found and flux is not None:
            row[f'{name}_is_lower_limit'] = name in low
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
        if low and row['alpha'] is not None:
            row['alpha'], row['alpha_err'], row['alpha_note'] = None, None, 'withheld'
    for name in source['bands']:        # inside this function a limit is an error of -1; the table has a flag and no error
        if row[f'{name}_flux'] is None:
            continue
        err = row[f'{name}_flux_err']
        row[f'{name}_is_limit'] = err is not None and err < 0
        if row[f'{name}_is_limit']:
            row[f'{name}_flux_err'] = None
    row['note'] = '; '.join(said)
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
            row = _row(CAL_COLUMNS, {'session': ctx.session_name, 'field': field,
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
