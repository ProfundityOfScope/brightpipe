"""
Image every split: a natural-weighted dirty image at a cell set by the
measured PSF beam, the detection statistic (peak over robust rms) read from
it, and a short clean inside a box around anything at CLEAN_SNR or better.
Unmasked cleaning runs away on the seven-antenna PSF, so no clean here is
ever unmasked.

A science field is taken as a whole, in this order (find_sources):

1. a dirty image of each subband over the search box: its brightest pixel
   and its rms;
2. a subband whose brightest pixel reaches DETECT_SNR has a detection
   there, and it is cleaned (so is any peak of CLEAN_SNR, for its flux);
3. around each detection the match ellipse is drawn, and the other subband
   is looked at inside it: its own brightest pixel when that lies inside,
   else the brightest pixel of its residual, its own peak cleaned away. At
   MATCH_SNR the other subband counts, and that pixel is cleaned as well;
4. two detections inside each other's ellipse are one source. Otherwise the
   field has two sources.

The sources go into ``ctx.detections`` and the catalog step classes them. A
field without a detection gets the same look around its brightest noise
peak: the measured chance rate of step 3.
"""

REQUIRES = ('applysplit',)   # steps that must be complete first

import os
import numpy as np
import casatools as ctools
import casatasks as ctasks

from .. import layout, ms, plots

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
DETECT_SNR = 6.0                # the one detection threshold: the brightest pixel of either band's search box
MATCH_MAJORS = 3.0              # the match ellipse around a detection: this many beam major axes along
MATCH_MINORS = 3.0              # the beam and this many minor axes across it (a peak can sit a comb tooth along)
MATCH_SNR = DETECT_SNR          # what the other band needs inside the ellipse: the same 6 sigma (Seth, 2026-12-09)
# FOR THE PAPER, the detection rule in a sentence or two (pick one, Seth has not chosen yet):
#   a. "In each band we take the brightest pixel of the search box and call it a detection if
#      it reaches 6 sigma. A detection is dual-band if the other band also reaches 6 sigma
#      within three beam widths of it."
#   b. "A source is detected when the brightest pixel of either band reaches 6 sigma. If the
#      other band also reaches 6 sigma at that position, to within three beam widths, it is a
#      dual-band detection; otherwise it is a single-band detection."
#   c. "We apply one threshold, 6 sigma, twice: once to find a source in either band, and once
#      to confirm it at the same position in the other band."
# "Three beam widths" and "the same position" both mean the match ellipse: semi-axes of three
# times the major and minor FWHM of the larger of the two beams, centered on the detection.
# A sentence the paper needs beside it: the other band is searched after its own brightest source
# has been removed, so that source's sidelobes cannot pass for a second one; and a field can hold
# two sources, one found by each band.
# The chance rate of the second look is measured, not argued: the same look is taken in every
# field without a detection, around its brightest noise peak, and catalog_fields.csv carries the
# result (match_snr of the rows of class none). On BB435O, 31 such fields reach 3.77 sigma at
# most. The ellipse there is 650 to 17000 times smaller than the search box (median 8000) and
# holds 25 to 230 beams (median 58), so 6 sigma inside it is far stricter than 6 sigma in the
# box; 5 was tried first and would have added one field on BB435O (P244P01, 5.2 sigma).
THRESHOLD_SIGMA = 1.5           # clean threshold in rms (absolute, not tclean's nsigma); the box is tiny, so deep is safe
SIDELOBE_RADIUS_MAS = 100.0     # where the largest PSF sidelobe is looked for
# what image_split measures, cleared when a split is skipped
MEASURED = ('cell', 'imsize', 'box_arcsec', 'offgrid_weight', 'beam', 'psf_sidelobe', 'rms', 'rms_ratio',
            'peak', 'peak_snr', 'neg_peak_snr', 'peak_pixel', 'peak_offset_mas', 'offset_mas',
            'cleaned', 'clean_ok', 'niter_done', 'resid_rms', 'resid_peak', 'flux_model')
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
# the log is PyBDSF's own, beside the FITS; _match is a second source, found inside the other band's ellipse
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
    return baseline, w_row[keep], 2.99792458e8 / top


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
    lam = 2.99792458e8 / freq[dd_spw[dd]]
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
    ia = ctools.image()
    ia.open(path)
    try:
        n = ia.shape()[0]
        c = n // 2
        half = min(half_px, c - 1)
        return ia.getchunk(blc=[c - half, c - half, 0, 0], trc=[c + half, c + half, 0, 0]).squeeze().T
    finally:
        ia.close()


def read_plane(path):
    """A CASA image as a 2-D array indexed [y, x], like a FITS array in
    numpy (the image tool returns [x, y])"""
    ia = ctools.image()
    ia.open(path)
    try:
        return ia.getchunk().squeeze().T
    finally:
        ia.close()


def export_cutout(image_path, fits_path, x, y):
    """CUTOUT_PX pixels around (x, y) of a CASA image as FITS, WCS kept;
    returns the pixel the cutout starts at"""
    ia = ctools.image()
    ia.open(image_path)
    try:
        n = ia.shape()[0]
        h = CUTOUT_PX // 2
        blc = [max(x - h, 0), max(y - h, 0), 0, 0]
        trc = [min(x + h - 1, n - 1), min(y + h - 1, n - 1), 0, 0]
        region = ctools.regionmanager().box(blc=blc, trc=trc)
        sub = ia.subimage(outfile='', region=region)
        sub.tofits(fits_path, overwrite=True)
        sub.close()
    finally:
        ia.close()
    return [blc[0], blc[1]]


def pixel_value(path, x, y):
    ia = ctools.image()
    ia.open(path)
    try:
        return float(ia.getchunk(blc=[x, y, 0, 0], trc=[x, y, 0, 0]).squeeze())
    finally:
        ia.close()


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
    if os.path.exists(prefix + '.mask'):        # an earlier clean of this split: this one has its own box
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


def in_ellipse(east, north, beam):
    """Inside the match ellipse of ``beam`` centered on zero offset"""
    along, across = beam_offsets(east, north, beam)
    return (along / MATCH_MAJORS) ** 2 + (across / MATCH_MINORS) ** 2 <= 1.0


def larger_beam(a, b):
    """The record of two splits whose beam has the longer major axis: the
    match ellipse takes its shape"""
    return a if a['beam'][1] >= b['beam'][1] else b


def reference_band(subbands):
    """The imaged subband with the highest peak over rms (the first on a
    tie): the stronger band of a field, or None"""
    best = None
    for name, src in subbands.items():
        if not src or src.get('peak_snr') is None:
            continue
        if best is None or src['peak_snr'] > subbands[best]['peak_snr']:
            best = name
    return best


def ellipse_stats(plane, cell, center, at, beam):
    """The brightest and the most negative pixel of ``plane`` (indexed [x, y],
    its pixel [0, 0] being ``center`` pixels below and right of the phase
    center) inside the match ellipse of ``beam`` around ``at`` (mas east,
    north): (peak, [i, j], minimum)"""
    xs = np.arange(plane.shape[0])[:, None]
    ys = np.arange(plane.shape[1])[None, :]
    east = -(xs - center[0]) * cell - at[0]
    north = (ys - center[1]) * cell - at[1]
    inside = in_ellipse(east, north, beam)
    nearest = np.unravel_index(np.argmin(east ** 2 + north ** 2), inside.shape)
    inside[nearest] = True                  # the position itself, whatever the rounding
    i, j = np.unravel_index(np.argmax(np.where(inside, plane, -np.inf)), plane.shape)
    return float(plane[i, j]), [int(i), int(j)], float(np.where(inside, plane, np.inf).min())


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


def same_position(a, b):
    """The brightest pixels of two splits' search boxes inside the match
    ellipse of each other"""
    offset = band_offset(a, b)
    if offset is None:
        return False
    return (offset[0] / MATCH_MAJORS) ** 2 + (offset[1] / MATCH_MINORS) ** 2 <= 1.0


def look_in_ellipse(path, src, ref):
    """What the image at ``path`` of the split ``src`` has inside the match
    ellipse around the peak of ``ref``, a band of the same field: the
    brightest pixel as a measurement, and the most negative one in sigma"""
    beam = larger_beam(src, ref)['beam']
    cell = src['cell']
    n = src['imsize']
    center = n // 2
    east0, north0 = ref['peak_offset_mas']
    xc = int(round(center - east0 / cell))
    yc = int(round(center + north0 / cell))
    half = int(np.ceil(max(MATCH_MAJORS * beam[1], MATCH_MINORS * beam[0]) / cell)) + 1
    x_lo, x_hi = min(max(xc - half, 0), n - 1), max(min(xc + half, n - 1), 0)
    y_lo, y_hi = min(max(yc - half, 0), n - 1), max(min(yc + half, n - 1), 0)
    ia = ctools.image()
    ia.open(path)
    try:
        plane = ia.getchunk(blc=[x_lo, y_lo, 0, 0], trc=[x_hi, y_hi, 0, 0])
    finally:
        ia.close()
    plane = plane.reshape(x_hi - x_lo + 1, y_hi - y_lo + 1)
    peak, at, low = ellipse_stats(plane, cell, (center - x_lo, center - y_lo), (east0, north0), beam)
    x, y = x_lo + at[0], y_lo + at[1]
    return {'own': False, 'pixel': [x, y],
            'offset_mas': [round(-(x - center) * cell, 2), round((y - center) * cell, 2)],
            'peak': peak, 'snr': peak / src['rms'], 'neg_snr': -low / src['rms']}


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


def start_split(ctx, field, subband, src):
    """Dirty image of one split, its statistics recorded in the sources entry.
    The CASA images stay on disk for the cleans and finish_split. Returns the
    dirty image's measurements, or None when the split is skipped."""
    prefix_rel = layout.image_prefix(field, subband)
    prefix = ctx.path(prefix_rel)
    vis = ctx.path(src['path'])
    is_cal = not ctx.is_science(field)
    n_ant = usable_antennas(src['ant_flagged'])
    src['n_ant'] = n_ant
    src.update(image_prefix=None, fits=None, residual=None, cutout_blc=None, png=None, skipped=None)
    if src.get('duplicate_of'):
        src['skipped'] = f'duplicate phase center of {src["duplicate_of"]}'
    elif n_ant < MIN_ANTENNAS:
        src['skipped'] = f'{n_ant} usable antennas, {MIN_ANTENNAS} needed'
    clear_products(prefix)
    for key in MEASURED:            # nothing of an earlier image survives
        src[key] = None
    if src['skipped']:
        return None

    cell, offgrid = choose_cell(vis, prefix)
    if is_cal:
        box = None
        imsize = CAL_IMSIZE
    else:
        box = box_halfwidth(src['dec'])
        imsize = int(ctools.synthesisutils().getOptimumSize(int(2000 * box / cell)))
    dirty = dirty_image(vis, field, prefix, cell, imsize)
    rms = dirty['rms']
    x, y = dirty['peak_pixel']
    center = imsize // 2
    east, north = -(x - center) * cell, (y - center) * cell
    src.update(cell=cell, imsize=imsize, box_arcsec=box, offgrid_weight=offgrid,
               beam=dirty['beam'], psf_sidelobe=dirty['psf_sidelobe'],
               rms=rms, rms_ratio=rms / src['rms_natural'] if src.get('rms_natural') else None,
               peak=dirty['peak'], peak_snr=dirty['peak'] / rms, neg_peak_snr=-dirty['min'] / rms,
               peak_pixel=[x, y], peak_offset_mas=[round(east, 2), round(north, 2)],
               offset_mas=round(float(np.hypot(east, north)), 2), cleaned=False)
    return dirty


def clean_split(ctx, field, subband, src, dirty, pixel):
    """Clean one split around ``pixel``; what clean_source reports"""
    prefix = ctx.path(layout.image_prefix(field, subband))
    params = CLEAN if ctx.is_science(field) else CAL_CLEAN
    # the dirty rms is inflated by the source's own sidelobes and the
    # prediction can run high on a poorly weighted split: take the lower
    rms_thermal = min(src.get('rms_natural') or src['rms'], src['rms'])
    return clean_source(ctx.path(src['path']), field, prefix, src['cell'], src['imsize'], dirty, pixel,
                        params, rms_thermal)


def own_peak(src):
    """A band's own brightest pixel as a source's measurement in that band"""
    return {'own': True, 'pixel': src['peak_pixel'], 'offset_mas': src['peak_offset_mas'],
            'peak': src['peak'], 'snr': src['peak_snr'], 'neg_snr': None}


def find_sources(ctx, field, subbands, dirty):
    """The sources of a science field, after each band's own peak has been
    cleaned. Each band whose brightest pixel reaches DETECT_SNR has a
    detection there; two detections inside each other's ellipse are one
    source, the stronger band its home. Around each detection the other band
    is looked at inside the match ellipse: its own peak when that lies
    inside, else the brightest pixel of its residual, which is cleaned too
    when it reaches MATCH_SNR. A field without a detection gets one entry
    around its brightest noise peak, the same look taken: the control.
    Returns [{'home': band, 'bands': {band: measurement}}], strongest first."""
    imaged = {}
    for name, src in subbands.items():
        if src.get('peak_snr') is not None:
            imaged[name] = src
    if not imaged:
        return []
    homes = []
    for name, src in imaged.items():
        if src['peak_snr'] >= DETECT_SNR:
            homes.append(name)
    if not homes:
        homes = [reference_band(imaged)]
    elif len(homes) == 2:
        if imaged[homes[1]]['peak_snr'] > imaged[homes[0]]['peak_snr']:
            homes.reverse()
        if same_position(imaged[homes[0]], imaged[homes[1]]):
            homes = homes[:1]
    sources = []
    for home in homes:
        ref = imaged[home]
        bands = {home: own_peak(ref)}
        for name, src in imaged.items():
            if name == home:
                continue
            if same_position(ref, src):
                bands[name] = own_peak(src)
                continue
            residual = ctx.path(layout.image_prefix(field, name)) + '.residual'
            seen = look_in_ellipse(residual, src, ref)
            if ref['peak_snr'] >= DETECT_SNR and seen['snr'] >= MATCH_SNR:
                seen.update(clean_split(ctx, field, name, src, dirty[name], seen['pixel']))
            bands[name] = seen
        sources.append({'home': home, 'bands': bands})
    return sources


def finish_split(ctx, field, subband, src, dirty, sources):
    """Export the cutouts of what was cleaned in one split (its own peak, and
    a second source found inside the other band's ellipse) and the quick-look
    PNG, and remove the CASA images"""
    prefix_rel = layout.image_prefix(field, subband)
    prefix = ctx.path(prefix_rel)
    rms = src['rms']
    x, y = src['peak_pixel']
    if src['cleaned']:
        # the whole box lives in the PNG and the numbers; FITS is a cutout
        src['cutout_blc'] = export_cutout(f'{prefix}.image', f'{prefix}.fits', x, y)
        export_cutout(f'{prefix}.residual', f'{prefix}_residual.fits', x, y)
        src['fits'] = f'{prefix_rel}.fits'
        src['residual'] = f'{prefix_rel}_residual.fits'
    looks = ''
    for source in sources:
        seen = source['bands'].get(subband)
        if seen is None:
            continue
        if seen['own']:
            for key in ('fits', 'residual', 'cutout_blc', 'cleaned', 'clean_ok', 'flux_model'):
                seen[key] = src[key]
            continue
        looks += f'; {seen["snr"]:.1f} sigma in the ellipse of the {source["home"]} peak'
        if seen.get('cleaned'):
            mx, my = seen['pixel']
            seen['cutout_blc'] = export_cutout(f'{prefix}.image', f'{prefix}_match.fits', mx, my)
            export_cutout(f'{prefix}.residual', f'{prefix}_match_residual.fits', mx, my)
            seen['fits'] = f'{prefix_rel}_match.fits'
            seen['residual'] = f'{prefix_rel}_match_residual.fits'

    state = 'cleaned' if src['cleaned'] else 'dirty'
    if src['cleaned'] and not src['clean_ok']:
        state = 'clean failed'
    title = (f'{ctx.session_id} {field} {subband}: peak {src["peak"] * 1e3:.2f} mJy '
             f'({src["peak_snr"]:.1f} sigma) at {src["offset_mas"]:.0f} mas{looks}; rms {rms * 1e6:.0f} uJy'
             + (f' (predicted {src["rms_natural"] * 1e6:.0f})' if src.get('rms_natural') else '')
             + f'; flagged {src["flagged"]:.0%}, {src["n_ant"]} antennas; {state}')
    plots.image_quicklook(read_plane(f'{prefix}.image'), read_center(f'{prefix}.psf', 128), src['cell'],
                          (x, y), f'{prefix}.png', beam=dirty['beam'], uv=uv_tracks(ctx.path(src['path'])), title=title)
    src['png'] = f'{prefix_rel}.png'
    src['image_prefix'] = prefix_rel
    tables = [f'{prefix}.{ext}' for ext in TCLEAN_EXTS if os.path.exists(f'{prefix}.{ext}')]
    ctasks.rmtables(tables)
    return (f'{field}/{subband}: {src["imsize"]} px at {src["cell"]} mas, peak {src["peak"] * 1e3:.2f} mJy '
            f'({src["peak_snr"]:.1f} sigma) at {src["offset_mas"]:.0f} mas{looks}, '
            f'rms {rms * 1e6:.0f} uJy, {state}')


def run(ctx):
    os.makedirs(ctx.path(layout.IMAGES), exist_ok=True)
    if ctx.detections is None:
        ctx.detections = {}
    for field, subbands in ctx.sources.items():
        if not ctx.wanted(field):
            continue
        science = ctx.is_science(field)
        dirty = {}
        for subband, src in subbands.items():
            made = start_split(ctx, field, subband, src)
            if made is None:
                print(f'[imaging] {field}/{subband}: skipped, {src["skipped"]}')
                continue
            dirty[subband] = made
            if not science or src['peak_snr'] >= CLEAN_SNR:
                src.update(clean_split(ctx, field, subband, src, made, src['peak_pixel']))
        sources = []
        if science:
            sources = find_sources(ctx, field, subbands, dirty)
            ctx.detections[field] = sources
        for subband, made in dirty.items():
            line = finish_split(ctx, field, subband, subbands[subband], made, sources)
            print(f'[imaging] {line}')
        if len(sources) > 1:
            print(f'[imaging] {field}: {len(sources)} sources in this field')
        ctx.save()
