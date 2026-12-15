"""
Image every split: a natural-weighted dirty image at a cell set by the
measured PSF beam, the detection statistic (peak over robust rms) read from
it, and a short clean inside a box around anything at CLEAN_SNR or better.
Unmasked cleaning runs away on the seven-antenna PSF, so no clean here is
ever unmasked.

A science field is taken as a whole and has one source at most, in this
order (find_source):

1. a dirty image of each subband over the search box, both on one grid (the
   finer of their two cells): its brightest pixel and its rms;
2. a dirty image of the two subbands together on that grid (joint_image).
   At DETECT_SNR its brightest pixel is the field's source, and each subband
   is read at that pixel of its own dirty image: at BAND_SNR it counts;
3. with the joint image under DETECT_SNR, a subband whose own brightest
   pixel reaches DETECT_SNR is the source, at that pixel: a source seen in
   one band only is not lost;
4. a subband that counts toward a detection has a point source fitted to
   its visibilities (fit_band): that is the flux the catalog reports;
5. each subband is cleaned once: at the source's pixel when it counts, else
   at its own brightest pixel when that reaches CLEAN_SNR.

The position comes from the joint image because the beam of one band has
sidelobes of about 0.9 of its peak tens of mas away, and noise or a phase
error puts a band's brightest pixel on one of them. The two bands have
their sidelobes at different places, so in the joint image they do not add
and the true position stands out. A second peak elsewhere in a band's box
is not a second source.

The source goes into ``ctx.detections`` and the catalog step classes it. A
field without a detection gets the same record around the brightest pixel
of its joint image: what the bands read at a noise peak.
"""

REQUIRES = ('applysplit',)   # steps that must be complete first

import os
import numpy as np
import casatools as ctools
import casatasks as ctasks

from .. import layout, ms, plots, uvfit

MAS = 2.06264806e8              # radians -> mas
PIXELS_PER_BEAM = 3             # cell = beam FWHM / 3
BEAM_DIP = 0.1                  # a rise this far above a dip ends the beam (the comb's teeth stay above 0.5)
TRIAL_PIXELS_PER_FRINGE = 10    # trial PSF cell = lambda / (this * B_max); the beam is measured on it
TRIAL_IMSIZE = 256
BOX_ARCSEC = (1.0, 1.5)         # search-box half-width at BOX_DEC[0] and BOX_DEC[1], linear between
BOX_DEC = (-20.0, -40.0)        # VLASS epoch-1 positions degrade southward (VLASS memo 13)
MAX_OFFGRID_WEIGHT = 0.01       # weight allowed to fall outside the uv grid at the chosen cell
MIN_ANTENNAS = 4                # fewer is one closure triangle: no closure amplitude, and a peak search on it is no limit
MIN_ANTENNA_DATA = 0.25         # an antenna counts with this fraction of its data unflagged (one scan of two)
CLEAN_SNR = 5.0                 # clean and measure at or above this dirty peak / rms
DETECT_SNR = 6.0                # the one detection threshold: the brightest pixel of the joint image, or of one band's
BAND_SNR = DETECT_SNR           # what a band needs at the source's pixel to count: the same 6 sigma (Seth, 2026-12-11)
OWN_PEAK_FRACTION = 0.8         # a counted band reading under this fraction of its own brightest pixel at the joint
                                # position has its peak on a sidelobe: its flux is a lower limit, no index (Seth, 2026-12-11)
JOINT = 'joint'                 # the name the joint image of a field takes where a split's takes its subband
# FOR THE PAPER, the detection rule (draft wording, 2026-12-11):
#   "Sources were identified as peaks above 6 sigma in an image made from both bands jointly.
#   A band in which the source reaches 6 sigma at the position of that peak counts as detected:
#   both bands make a dual-band detection, one a single-band detection. A band whose own image
#   reaches 6 sigma while the joint image does not is a single-band detection at its own peak."
# Why the joint image (measured on copies of BB435A and BB435O, 2026-12-11): the highest sidelobe
# within 100 mas is 0.30 of the peak in the joint beam against 0.41 and 0.47 in the bands on A
# (median of 61 fields), and 0.67 against 0.85 and 0.93 on O (37 fields). With A cut down to
# the coverage O's detections had (one scan, five antennas), the joint peak stayed on the known
# position in 19 of 19 sources, and the brightest pixel of the upper band alone in 6 of 20.
# The chance rate: on 92 fields with nothing found the joint image reaches 5.85 sigma at most,
# and the weaker band read at that pixel 3.87 sigma at most.
FIT_FAR_BEAMS = 0.5             # a free fit that ends farther than this from the source, in beam widths along and
                                # across the beam, has left its peak: the position is then held (Seth chose the free
                                # fit, 2026-12-14; the cut is a guard, the fits of BB435A and BB435O moved 0.2 mas
                                # at the median)
THRESHOLD_SIGMA = 1.5           # clean threshold in rms (absolute, not tclean's nsigma); the box is tiny, so deep is safe
SIDELOBE_RADIUS_MAS = 100.0     # where the largest PSF sidelobe is looked for
# what image_split measures, cleared when a split is skipped
MEASURED = ('cell', 'imsize', 'box_arcsec', 'offgrid_weight', 'beam', 'psf_sidelobe', 'rms', 'rms_ratio',
            'peak', 'peak_snr', 'neg_peak_snr', 'peak_pixel', 'peak_offset_mas', 'offset_mas',
            'cleaned', 'clean_pixel', 'clean_ok', 'niter_done', 'resid_rms', 'resid_peak', 'flux_model')
# The clean box is sized in beam minor axes (the resolution): a point source
# cleaned inside a box the length of the beam's ridge spreads into components
# along it, which no restoring beam can put back together.
CLEAN = dict(niter=100, gain=0.1, cycleniter=100, box_minors=2)       # targets: one major cycle is enough in a 13 px box
CAL_CLEAN = dict(niter=300, gain=0.1, cycleniter=50, box_minors=10)   # calibrators (quality check only)
CAL_IMSIZE = 512
CUTOUT_PX = 1024                # FITS kept per cleaned split: this many pixels around the peak

# Products of one image prefix, deliberately explicit.
TCLEAN_EXTS = ('image', 'model', 'psf', 'residual', 'sumwt', 'pb', 'mask',
               'image.pbcor', 'weight')
# the source list and the log are PyBDSF's, written by the catalog step beside the FITS. The
# _match files are no longer written; those of a session imaged before 2026-12-09 are cleared
FILE_EXTS = ('.fits', '_residual.fits', '.png', '_srl.csv', '.fits.pybdsf.log',
             '_match.fits', '_match_residual.fits', '_match_srl.csv', '_match.fits.pybdsf.log')


def clear_products(prefix):
    """Remove every image product of ``prefix``, CASA images and exported files"""
    tables = []
    for ext in TCLEAN_EXTS:
        if os.path.exists(f'{prefix}.{ext}'):
            tables.append(f'{prefix}.{ext}')
    if tables:
        ctasks.rmtables(tables)
    for ext in FILE_EXTS:
        if os.path.exists(prefix + ext):
            os.remove(prefix + ext)


def box_halfwidth(dec_deg):
    """Search-box half-width in arcsec at a declination"""
    north, south = BOX_DEC
    frac = (north - dec_deg) / (north - south)
    frac = min(max(frac, 0.0), 1.0)
    return BOX_ARCSEC[0] + frac * (BOX_ARCSEC[1] - BOX_ARCSEC[0])


def uv_weights(vis):
    """Projected baseline (m) and gridded weight of every row with unflagged
    data, and the shortest wavelength (m) in the split"""
    with ms.open_table(vis) as tb:
        uvw = tb.getcol('UVW')
        weight = tb.getcol('WEIGHT')[0]
        flag = tb.getcol('FLAG')[0]
    with ms.open_table(os.path.join(vis, 'SPECTRAL_WINDOW')) as tb:
        top = 0.0
        for i in range(tb.nrows()):
            top = max(top, float(np.max(tb.getcell('CHAN_FREQ', i))))
    w_row = weight * (~flag).sum(axis=0)
    keep = w_row > 0
    baseline = np.hypot(uvw[0], uvw[1])[keep]
    return baseline, w_row[keep], ms.LIGHT_M_S / top


def uv_tracks(vis):
    """u, v (megawavelengths, one conjugate) of the unflagged rows, the
    antenna pair of each, and the antenna names, for the quicklook"""
    with ms.open_table(vis) as tb:
        uvw = tb.getcol('UVW')
        a1 = tb.getcol('ANTENNA1')
        a2 = tb.getcol('ANTENNA2')
        dd = tb.getcol('DATA_DESC_ID')
        flag = tb.getcol('FLAG')[0]
    with ms.open_table(os.path.join(vis, 'SPECTRAL_WINDOW')) as tb:
        freq = np.array([np.mean(tb.getcell('CHAN_FREQ', i)) for i in range(tb.nrows())])
    with ms.open_table(os.path.join(vis, 'DATA_DESCRIPTION')) as tb:
        dd_spw = tb.getcol('SPECTRAL_WINDOW_ID')
    with ms.open_table(os.path.join(vis, 'ANTENNA')) as tb:
        names = [str(n) for n in tb.getcol('NAME')]
    keep = ~flag.all(axis=0) & (a1 != a2)
    lam = ms.LIGHT_M_S / freq[dd_spw[dd]]
    return {'u': (uvw[0] / lam / 1e6)[keep], 'v': (uvw[1] / lam / 1e6)[keep],
            'a1': a1[keep], 'a2': a2[keep], 'names': names}


def offgrid_weight(baseline, w_row, lam, cell_mas):
    """Fraction of the weight beyond the uv radius a cell can grid"""
    radius = lam / (2 * cell_mas / MAS)
    return float(w_row[baseline > radius].sum() / w_row.sum())


def beam_widths(psf, cell_mas, step_deg=5):
    """(minor FWHM, major FWHM, sky position angle of the major axis) of the
    PSF main beam in mas and degrees. Along each line through the center the
    beam ends at the half-maximum crossing (interpolated between pixels) or
    at the first dip, whichever comes first: along the comb of a sparse
    array the sidelobes stay above half maximum, and without the dip rule
    the "beam" would run across several of them."""
    n = psf.shape[0]
    c = n // 2
    widths = {}
    for pa in range(0, 180, step_deg):
        dx = np.sin(np.radians(pa))
        dy = np.cos(np.radians(pa))
        previous = 1.0
        lowest, r_lowest = 1.0, 0
        r_half = c - 1
        for r in range(1, c):
            value = psf[int(round(c + r * dy)), int(round(c + r * dx))]
            if value < 0.5:
                r_half = r - 1 + (previous - 0.5) / (previous - value)
                break
            if value < lowest:
                lowest, r_lowest = value, r
            elif value > lowest + BEAM_DIP:      # risen well above the dip: the beam ended there
                r_half = r_lowest
                break
            previous = value
        widths[pa] = 2 * r_half * cell_mas
    minor = min(widths.values())
    major = max(widths.values())
    pa_major = 0
    for pa, width in widths.items():
        if width == major:
            pa_major = pa
    # pixel x runs west, so a pixel angle p is a sky position angle of 180 - p
    return minor, major, float((180 - pa_major) % 180)


def read_center(path, half_px):
    """The central (2 half_px + 1)^2 pixels of a CASA image, as [y, x]"""
    with ms.open_image(path) as ia:
        n = ia.shape()[0]
        c = n // 2
        half = min(half_px, c - 1)
        return ia.getchunk(blc=[c - half, c - half, 0, 0], trc=[c + half, c + half, 0, 0]).squeeze().T


def read_plane(path):
    """A CASA image as a 2-D array indexed [y, x], like a FITS array in
    numpy (the image tool returns [x, y])"""
    with ms.open_image(path) as ia:
        return ia.getchunk().squeeze().T


def export_cutout(image_path, fits_path, x, y):
    """CUTOUT_PX pixels around (x, y) of a CASA image as FITS, WCS kept;
    returns the pixel the cutout starts at"""
    with ms.open_image(image_path) as ia:
        n = ia.shape()[0]
        h = CUTOUT_PX // 2
        blc = [max(x - h, 0), max(y - h, 0), 0, 0]
        trc = [min(x + h - 1, n - 1), min(y + h - 1, n - 1), 0, 0]
        region = ctools.regionmanager().box(blc=blc, trc=trc)
        sub = ia.subimage(outfile='', region=region)
        try:
            sub.tofits(fits_path, overwrite=True, history=False)      # CASA's history cards hold the full path of the split
        finally:
            sub.close()
    return [blc[0], blc[1]]


def pixel_value(path, x, y):
    with ms.open_image(path) as ia:
        return float(ia.getchunk(blc=[x, y, 0, 0], trc=[x, y, 0, 0]).squeeze())


def choose_cell(vis, prefix):
    """Cell (mas) from the PSF main beam measured on a small, finely sampled
    trial PSF, kept fine enough that at most MAX_OFFGRID_WEIGHT of the
    weight falls outside the uv grid. Returns (cell, off-grid fraction)."""
    baseline, w_row, lam = uv_weights(vis)
    trial = lam / (TRIAL_PIXELS_PER_FRINGE * baseline.max()) * MAS
    ctasks.tclean(vis=vis, imagename=prefix + '.trial', imsize=TRIAL_IMSIZE, cell=f'{trial}mas',
                  niter=0, calcres=False, weighting='natural', interactive=False)
    minor = beam_widths(read_plane(prefix + '.trial.psf'), trial)[0]
    clear_products(prefix + '.trial')
    cell = minor / PIXELS_PER_BEAM
    off = offgrid_weight(baseline, w_row, lam, cell)
    if off > MAX_OFFGRID_WEIGHT:
        order = np.argsort(baseline)
        enclosed = np.cumsum(w_row[order]) / w_row.sum()
        b_keep = baseline[order][np.searchsorted(enclosed, 1 - MAX_OFFGRID_WEIGHT)]
        cell = lam / (2 * b_keep) * MAS
        off = offgrid_weight(baseline, w_row, lam, cell)
    return round(float(cell), 4), round(off, 4)


def image_stats(path):
    """Robust rms, peak, its pixel and the most negative pixel of an image"""
    st = ctasks.imstat(path)
    return {'rms': float(st['medabsdevmed'][0]) * 1.4826,
            'peak': float(st['max'][0]),
            'peak_pixel': [int(st['maxpos'][0]), int(st['maxpos'][1])],
            'min': float(st['min'][0])}


def psf_stats(prefix, cell):
    """Beam widths and the largest sidelobe within SIDELOBE_RADIUS_MAS"""
    half = max(int(SIDELOBE_RADIUS_MAS / cell) + 2, 32)
    psf = read_center(prefix + '.psf', half)
    minor, major, pa = beam_widths(psf, cell)
    c = psf.shape[0] // 2
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    outside = np.hypot(xx, yy) * cell > major
    sidelobe = float(np.abs(psf[outside]).max()) if outside.any() else 0.0
    return {'beam': [round(minor, 3), round(major, 3), round(pa, 1)],
            'psf_sidelobe': round(sidelobe, 3)}


def dirty_image(vis, field, prefix, cell, imsize):
    """Natural-weighted dirty image and PSF; returns their measurements"""
    ctasks.tclean(vis=vis, field=field, imagename=prefix, imsize=imsize, cell=f'{cell}mas',
                  niter=0, weighting='natural', deconvolver='hogbom', interactive=False,
                  savemodel='none')
    stats = image_stats(prefix + '.residual')
    stats.update(psf_stats(prefix, cell))
    return stats


def clean_source(vis, field, prefix, cell, imsize, dirty, pixel, params, rms_thermal):
    """Short clean inside a box around ``pixel`` down to THRESHOLD_SIGMA
    times the rms, restored with the measured beam ellipse so the image shows
    the resolution the array had. Returns what happened and whether it helped."""
    x, y = pixel
    minor, major, pa = dirty['beam']
    half = max(int(round(params['box_minors'] * minor / cell)), 2)
    box = f'box[[{x - half}pix,{y - half}pix],[{x + half}pix,{y + half}pix]]'
    if os.path.exists(prefix + '.mask'):        # a mask already there would be used in place of the box
        ctasks.rmtables(prefix + '.mask')
    ret = ctasks.tclean(vis=vis, field=field, imagename=prefix, imsize=imsize, cell=f'{cell}mas',
                        weighting='natural', deconvolver='hogbom', interactive=False,
                        savemodel='none', restart=True, calcpsf=False, calcres=False,
                        mask=box, niter=params['niter'], gain=params['gain'],
                        cycleniter=params['cycleniter'],
                        threshold=f'{THRESHOLD_SIGMA * rms_thermal}Jy',
                        restoringbeam=[f'{major}mas', f'{minor}mas', f'{pa}deg'])
    resid = image_stats(prefix + '.residual')
    edge = imsize - 1                           # a peak can sit at the edge of the image; imstat wants its box inside
    model_box = f'{max(x - half, 0)},{max(y - half, 0)},{min(x + half, edge)},{min(y + half, edge)}'
    model = float(ctasks.imstat(prefix + '.model', box=model_box)['sum'][0])
    done = int(ret['iterdone']) if isinstance(ret, dict) and 'iterdone' in ret else None
    return {'cleaned': True,
            'niter_done': done,
            'resid_rms': resid['rms'],
            'resid_peak': resid['peak'],
            'flux_model': model + pixel_value(prefix + '.residual', x, y),
            'clean_ok': bool(resid['rms'] <= 1.1 * dirty['rms'] and resid['peak'] <= dirty['peak'])}


def beam_offsets(east, north, beam):
    """Offsets (mas east and north) in major axes along the beam and minor
    axes across it"""
    minor, major, pa = beam
    angle = np.radians(pa)
    along = east * np.sin(angle) + north * np.cos(angle)
    across = east * np.cos(angle) - north * np.sin(angle)
    return np.abs(along) / major, np.abs(across) / minor


def larger_beam(a, b):
    """The record of two splits whose beam has the longer major axis"""
    return a if a['beam'][1] >= b['beam'][1] else b


def band_offset(a, b):
    """How far apart two splits put the brightest pixels of their search
    boxes along and across the larger of their beams, in its major and minor
    axes; None when either has no peak"""
    if not a or not b or a.get('peak_offset_mas') is None or b.get('peak_offset_mas') is None:
        return None
    east = b['peak_offset_mas'][0] - a['peak_offset_mas'][0]
    north = b['peak_offset_mas'][1] - a['peak_offset_mas'][1]
    along, across = beam_offsets(east, north, larger_beam(a, b)['beam'])
    return float(along), float(across)


def antennas_with_data(ant_flagged, minimum):
    """How many antennas have data and at least ``minimum`` of it unflagged"""
    n = 0
    for fraction in ant_flagged.values():
        if fraction < 1.0 and 1.0 - fraction >= minimum:
            n += 1
    return n


def usable_antennas(ant_flagged):
    """Antennas that count toward the MIN_ANTENNAS a split needs to be imaged"""
    return antennas_with_data(ant_flagged, MIN_ANTENNA_DATA)


def common_grid(ctx, field, subbands):
    """(cell, {subband: off-grid fraction}) of a science field: the finer of
    the cells its subbands choose, so that a pixel is the same position in
    each of them and in the joint image. None when no subband will be imaged"""
    cell = None
    offgrid = {}
    for subband, split in subbands.items():
        if split.get('duplicate_of') or usable_antennas(split['ant_flagged']) < MIN_ANTENNAS:
            continue
        own, off = choose_cell(ctx.path(split['path']), ctx.path(layout.image_prefix(field, subband)))
        offgrid[subband] = off          # at its own cell; a finer one loses no more
        if cell is None or own < cell:
            cell = own
    if cell is None:
        return None
    return cell, offgrid


def start_split(ctx, field, subband, split, grid=None):
    """Dirty image of one split, its statistics recorded in the sources entry.
    The CASA images stay on disk for the cleans and finish_split. ``grid`` is
    what common_grid gave for the field; without it the split chooses its own
    cell. Returns the dirty image's measurements, or None when the split is
    skipped."""
    prefix_rel = layout.image_prefix(field, subband)
    prefix = ctx.path(prefix_rel)
    vis = ctx.path(split['path'])
    is_cal = not ctx.is_science(field)
    n_ant = usable_antennas(split['ant_flagged'])
    split['n_ant'] = n_ant
    split.update(image_prefix=None, fits=None, residual=None, cutout_blc=None, png=None, skipped=None)
    if split.get('duplicate_of'):
        split['skipped'] = f'duplicate phase center of {split["duplicate_of"]}'
    elif n_ant < MIN_ANTENNAS:
        split['skipped'] = f'{n_ant} usable antennas, {MIN_ANTENNAS} needed'
    clear_products(prefix)
    for key in MEASURED:            # nothing of an earlier image survives
        split[key] = None
    if split['skipped']:
        return None

    if grid is None:
        cell, offgrid = choose_cell(vis, prefix)
    else:
        cell, offgrid = grid[0], grid[1][subband]
    if is_cal:
        box = None
        imsize = CAL_IMSIZE
    else:
        box = box_halfwidth(split['dec'])
        imsize = int(ctools.synthesisutils().getOptimumSize(int(2000 * box / cell)))
    dirty = dirty_image(vis, field, prefix, cell, imsize)
    rms = dirty['rms']
    x, y = dirty['peak_pixel']
    center = imsize // 2
    east, north = -(x - center) * cell, (y - center) * cell
    split.update(cell=cell, imsize=imsize, box_arcsec=box, offgrid_weight=offgrid,
               beam=dirty['beam'], psf_sidelobe=dirty['psf_sidelobe'],
               rms=rms, rms_ratio=rms / split['rms_natural'] if split.get('rms_natural') else None,
               peak=dirty['peak'], peak_snr=dirty['peak'] / rms, neg_peak_snr=-dirty['min'] / rms,
               peak_pixel=[x, y], peak_offset_mas=[round(east, 2), round(north, 2)],
               offset_mas=round(float(np.hypot(east, north)), 2), cleaned=False)
    return dirty


def clean_split(ctx, field, subband, split, dirty, pixel):
    """Clean one split around ``pixel``; what clean_source reports, and the pixel"""
    prefix = ctx.path(layout.image_prefix(field, subband))
    params = CLEAN if ctx.is_science(field) else CAL_CLEAN
    # the dirty rms is inflated by the source's own sidelobes and the
    # prediction can run high on a poorly weighted split: take the lower
    rms_thermal = min(split.get('rms_natural') or split['rms'], split['rms'])
    done = clean_source(ctx.path(split['path']), field, prefix, split['cell'], split['imsize'], dirty, pixel,
                        params, rms_thermal)
    done['clean_pixel'] = [int(pixel[0]), int(pixel[1])]
    return done


def joint_image(ctx, field, subbands, dirty):
    """Dirty image of the imaged subbands of a science field together, on the
    grid they share. Returns its measurements, or None when fewer than two
    subbands were imaged. The CASA images stay on disk for finish_joint."""
    names = []
    for name in subbands:
        if name in dirty:
            names.append(name)
    if len(names) < 2:
        return None
    first = subbands[names[0]]
    prefix = ctx.path(layout.image_prefix(field, JOINT))
    clear_products(prefix)
    vis = []
    for name in names:
        vis.append(ctx.path(subbands[name]['path']))
    cell, imsize = first['cell'], first['imsize']
    made = dirty_image(vis, field, prefix, cell, imsize)
    x, y = made['peak_pixel']
    center = imsize // 2
    return {'bands': names, 'rms': made['rms'], 'peak': made['peak'], 'snr': made['peak'] / made['rms'],
            'neg_snr': -made['min'] / made['rms'], 'pixel': [x, y],
            'offset_mas': [round(-(x - center) * cell, 2), round((y - center) * cell, 2)],
            'beam': made['beam'], 'psf_sidelobe': made['psf_sidelobe'], 'cell': cell, 'imsize': imsize}


def read_band(ctx, field, name, split, pixel, offset_mas):
    """What the dirty image of one subband has at ``pixel``: a measurement,
    with the fraction of the band's own brightest pixel that it is"""
    if pixel == split['peak_pixel']:
        value = split['peak']
    else:
        dirty = ctx.path(layout.image_prefix(field, name)) + '.residual'       # no clean yet: the dirty image
        value = pixel_value(dirty, pixel[0], pixel[1])
    return {'pixel': [int(pixel[0]), int(pixel[1])], 'offset_mas': offset_mas, 'peak': value,
            'snr': value / split['rms'], 'own_fraction': value / split['peak']}


def find_source(ctx, field, subbands, joint):
    """The source of a science field, from the dirty images of its bands and
    their joint image (called before any clean). At DETECT_SNR the brightest
    pixel of the joint image is the source ('via': 'joint'). Under it, a band
    whose own brightest pixel reaches DETECT_SNR is ('via': 'band'), the
    stronger when both do. Every imaged band is read at the source's pixel,
    and the stronger one there is its home. A field without a detection gets
    the same record around the brightest pixel of its joint image: the
    control. Returns {'via', 'snr' (what was held against DETECT_SNR),
    'joint', 'home', 'bands': {band: measurement}}, or None when no band
    was imaged."""
    strongest = None
    for name, split in subbands.items():
        if not split or split.get('peak_snr') is None:
            continue
        if strongest is None or split['peak_snr'] > subbands[strongest]['peak_snr']:
            strongest = name
    if strongest is None:
        return None
    via = 'joint'
    if joint is None or (joint['snr'] < DETECT_SNR and subbands[strongest]['peak_snr'] >= DETECT_SNR):
        via = 'band'
    if via == 'joint':
        pixel, offset, snr = joint['pixel'], joint['offset_mas'], joint['snr']
    else:
        ref = subbands[strongest]
        pixel, offset, snr = ref['peak_pixel'], ref['peak_offset_mas'], ref['peak_snr']
    bands = {}
    home = None
    for name, split in subbands.items():
        if not split or split.get('peak_snr') is None:
            continue
        bands[name] = read_band(ctx, field, name, split, pixel, offset)
        if home is None or bands[name]['snr'] > bands[home]['snr']:
            home = name
    if via == 'band':
        home = strongest
    return {'via': via, 'snr': snr, 'joint': joint, 'home': home, 'bands': bands}


def fit_band(ctx, split, seen):
    """The flux of one band that counts toward a source: a point source
    fitted to the band's visibilities (uvmodelfit), flux and position free,
    started at the source with the value the dirty image has there. Returns
    {'fit_flux' (Jy), 'fit_moved_mas' (where the fit ended, east and north of
    the source), 'fit_note'}. A fit that leaves its peak or fails is made
    again with the position held, and the note says so; when that fails too
    there is no flux."""
    east, north = seen['offset_mas']
    vis = ctx.path(split['path'])
    start = max(seen['peak'], split['rms'])
    work = ctx.path(layout.IMAGES)
    got = uvfit.fit_point(vis, split['ra'], split['dec'], start, east, north, free=True, workdir=work)
    if got is not None and np.isfinite(got[0]) and got[0] > 0:
        moved = [got[1] - east, got[2] - north]
        along, across = beam_offsets(moved[0], moved[1], split['beam'])
        if along ** 2 + across ** 2 <= FIT_FAR_BEAMS ** 2:
            return {'fit_flux': got[0], 'fit_moved_mas': moved, 'fit_note': None}
        note = f'the free fit ended {np.hypot(moved[0], moved[1]):.1f} mas from the source, position held'
    else:
        note = 'the free fit failed, position held'
    got = uvfit.fit_point(vis, split['ra'], split['dec'], start, east, north, free=False, workdir=work)
    if got is not None and np.isfinite(got[0]) and got[0] > 0:
        return {'fit_flux': got[0], 'fit_moved_mas': None, 'fit_note': note}
    return {'fit_flux': None, 'fit_moved_mas': None, 'fit_note': 'no fit at the source'}


def counted(source, band):
    """True when ``band`` counts toward a source: its home band, or the
    other band when it reaches BAND_SNR at the source's pixel"""
    seen = source['bands'].get(band)
    if seen is None:
        return False
    return band == source['home'] or seen['snr'] >= BAND_SNR


def where_to_clean(split, source, subband):
    """The pixel a science split is cleaned at, or None: the source's when
    the band counts toward a detection, else its own brightest when that
    reaches CLEAN_SNR (for its image)"""
    if source['snr'] >= DETECT_SNR and counted(source, subband):
        return source['bands'][subband]['pixel']
    if split['peak_snr'] >= CLEAN_SNR:
        return split['peak_pixel']
    return None


def finish_joint(ctx, field, source):
    """Keep a cutout of the joint dirty image around a detection found in
    it, and remove the CASA images of the joint image"""
    joint = source.get('joint') if source else None
    if joint is None:
        return
    prefix_rel = layout.image_prefix(field, JOINT)
    prefix = ctx.path(prefix_rel)
    if source['via'] == 'joint' and source['snr'] >= DETECT_SNR:
        x, y = joint['pixel']
        joint['cutout_blc'] = export_cutout(f'{prefix}.residual', f'{prefix}.fits', x, y)
        joint['fits'] = f'{prefix_rel}.fits'
    tables = [f'{prefix}.{ext}' for ext in TCLEAN_EXTS if os.path.exists(f'{prefix}.{ext}')]
    ctasks.rmtables(tables)


def finish_split(ctx, field, subband, split, dirty, source):
    """Export the cutout of what was cleaned in one split and the quick-look
    PNG, both around the pixel it was cleaned at (its brightest pixel when
    it was not), and remove the CASA images"""
    prefix_rel = layout.image_prefix(field, subband)
    prefix = ctx.path(prefix_rel)
    rms = split['rms']
    x, y = split['peak_pixel']
    if split['cleaned']:
        x, y = split['clean_pixel']
        # the whole box lives in the PNG and the numbers; FITS is a cutout
        split['cutout_blc'] = export_cutout(f'{prefix}.image', f'{prefix}.fits', x, y)
        export_cutout(f'{prefix}.residual', f'{prefix}_residual.fits', x, y)
        split['fits'] = f'{prefix_rel}.fits'
        split['residual'] = f'{prefix_rel}_residual.fits'
    looks = ''
    if source is not None and subband in source['bands']:
        seen = source['bands'][subband]
        if seen['pixel'] != split['peak_pixel']:
            where = 'joint image' if source['via'] == 'joint' else f'{source["home"]} band'
            looks = f'; {seen["snr"]:.1f} sigma at the brightest pixel of the {where}'

    state = 'cleaned' if split['cleaned'] else 'dirty'
    if split['cleaned'] and not split['clean_ok']:
        state = 'clean failed'
    title = (f'{ctx.session_name} {field} {subband}: peak {split["peak"] * 1e3:.2f} mJy '
             f'({split["peak_snr"]:.1f} sigma) at {split["offset_mas"]:.0f} mas{looks}; rms {rms * 1e6:.0f} uJy'
             + (f' (predicted {split["rms_natural"] * 1e6:.0f})' if split.get('rms_natural') else '')
             + f'; flagged {split["flagged"]:.0%}, {split["n_ant"]} antennas; {state}')
    plots.image_quicklook(read_plane(f'{prefix}.image'), read_center(f'{prefix}.psf', 128), split['cell'],
                          (x, y), f'{prefix}.png', beam=dirty['beam'], uv=uv_tracks(ctx.path(split['path'])), title=title)
    split['png'] = f'{prefix_rel}.png'
    split['image_prefix'] = prefix_rel
    tables = [f'{prefix}.{ext}' for ext in TCLEAN_EXTS if os.path.exists(f'{prefix}.{ext}')]
    ctasks.rmtables(tables)
    return (f'{field}/{subband}: {split["imsize"]} px at {split["cell"]} mas, peak {split["peak"] * 1e3:.2f} mJy '
            f'({split["peak_snr"]:.1f} sigma) at {split["offset_mas"]:.0f} mas{looks}, '
            f'rms {rms * 1e6:.0f} uJy, {state}')


def run(ctx):
    os.makedirs(ctx.path(layout.IMAGES), exist_ok=True)
    if ctx.detections is None:
        ctx.detections = {}
    for field, subbands in ctx.sources.items():
        if not ctx.wanted(field):
            continue
        science = ctx.is_science(field)
        grid = None
        if science:
            grid = common_grid(ctx, field, subbands)
        dirty = {}
        for subband, split in subbands.items():
            made = start_split(ctx, field, subband, split, grid)
            if made is None:
                print(f'[imaging] {field}/{subband}: skipped, {split["skipped"]}')
                continue
            dirty[subband] = made
        source = None
        if science:
            joint = joint_image(ctx, field, subbands, dirty)
            source = find_source(ctx, field, subbands, joint)       # on the dirty images, before any clean
            ctx.detections[field] = source
            if source is not None and source['snr'] >= DETECT_SNR:
                for subband, seen in source['bands'].items():
                    if counted(source, subband):
                        seen.update(fit_band(ctx, subbands[subband], seen))
                        if seen['fit_flux'] is not None:
                            print(f'[imaging] {field}/{subband}: fitted flux {seen["fit_flux"] * 1e3:.2f} mJy')
        for subband, made in dirty.items():
            split = subbands[subband]
            pixel = split['peak_pixel']                          # a calibrator is always cleaned, at its peak
            if science:
                pixel = where_to_clean(split, source, subband)
            if pixel is not None:
                split.update(clean_split(ctx, field, subband, split, made, pixel))
            line = finish_split(ctx, field, subband, split, made, source)
            print(f'[imaging] {line}')
        if science and source is not None and source.get('joint'):
            joint = source['joint']
            print(f'[imaging] {field}/{JOINT}: {joint["snr"]:.1f} sigma at {np.hypot(*joint["offset_mas"]):.0f} mas, '
                  f'rms {joint["rms"] * 1e6:.0f} uJy, highest sidelobe {joint["psf_sidelobe"]}; '
                  f'source found in the {source["via"]} image' + ('' if source['snr'] >= DETECT_SNR else ': none'))
            finish_joint(ctx, field, source)
        ctx.save()
