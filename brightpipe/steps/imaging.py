"""
Find the source of every science field in the joint image of its two bands
and fit its flux in each band's visibilities. In this order:

1. a dirty image of each band over the search box, both on one grid, for
   the rms of the band;
2. a dirty image of the two bands together on that grid (joint_image). Its
   brightest pixel is the source of the field when it reaches
   classes.DETECT_SNR. A field with data in one band only has the image of
   that band in its place;
3. uvmodelfit on each band, a point source started at that pixel, flux and
   position free (fit_bands). That is the flux the catalog reports;
4. for a detection, a short clean of the joint image at the source, which is
   the picture the detections sheet and the shortlist show, and of each band
   at the same pixel, for the PyBDSF table.

Nothing is decided on the image of one band, where there is a second: the
beam of one band has sidelobes of about 0.9 of its peak tens of mas away,
and noise or a phase error puts its brightest pixel on one of them. The two
bands have their sidelobes at different places, so in the joint image they
do not add and the true position stands out.

Every field is fitted, with a detection or without, and what was measured
goes into ``ctx.detections``. So the two thresholds in classes.py can be
changed with a rerun of the catalog step alone, and the fields with nothing
found say what a fit makes of noise. Every clean is inside a small box:
unmasked cleaning runs away on the seven-antenna PSF.
"""

REQUIRES = ('applysplit',)   # steps that must be complete first

import os
import numpy as np
import casatools as ctools
import casatasks as ctasks

from .. import layout, ms, plots, uvfit
from ..classes import DETECT_SNR

MAS = 2.06264806e8              # radians -> mas
CELL_MAS = 0.3                  # pixel size of every image (Seth, 2026-12-15): the longest VLBA baseline, 8600 km, has a
                                # fringe of 0.9 mas at the top of the upper band, so three pixels across it
BEAM_DIP = 0.1                  # a rise this far above a dip ends the beam (the comb's teeth stay above 0.5)
BOX_ARCSEC = (1.0, 1.5)         # search-box half-width at BOX_DEC[0] and BOX_DEC[1], linear between
BOX_DEC = (-20.0, -40.0)        # VLASS epoch-1 positions degrade southward (VLASS memo 13)
MIN_ANTENNAS = 4                # fewer is one closure triangle: no closure amplitude, and a peak search on it is no limit
MIN_ANTENNA_DATA = 0.25         # an antenna counts with this fraction of its data unflagged (one scan of two)
JOINT = 'joint'                 # the name the joint image of a field takes where a split's takes its subband
# Why the joint image (measured on copies of BB435A and BB435O, 2026-12-11): the highest sidelobe
# within 100 mas is 0.30 of the peak in the joint beam against 0.41 and 0.47 in the bands on A
# (median of 61 fields), and 0.67 against 0.85 and 0.93 on O (37 fields). With A cut down to
# the coverage O's detections had (one scan, five antennas), the joint peak stayed on the known
# position in 19 of 19 sources, and the brightest pixel of the upper band alone in 6 of 20.
THRESHOLD_SIGMA = 1.5           # clean threshold in rms (absolute, not tclean's nsigma); the box is tiny, so deep is safe
BEAM_SEARCH_MAS = 100.0         # half-width of the piece of the PSF the beam is measured on
UV_GRID = 0.5                   # megawavelengths: the uv points kept for the shortlist are the distinct ones on this grid
# what image_split measures, cleared when a split is skipped
MEASURED = ('cell', 'imsize', 'box_arcsec', 'beam', 'rms', 'rms_ratio',
            'peak', 'peak_snr', 'neg_peak_snr', 'peak_pixel', 'peak_radec', 'peak_offset_mas', 'offset_mas',
            'cleaned', 'clean_pixel', 'clean_ok', 'niter_done', 'resid_rms', 'resid_peak', 'flux_model')
# The clean box is sized in beam minor axes (the resolution): a point source
# cleaned inside a box the length of the beam's ridge spreads into components
# along it, which no restoring beam can put back together.
CLEAN = dict(niter=100, gain=0.1, cycleniter=100, box_minors=2)       # targets: one major cycle is enough in a box this small
CAL_CLEAN = dict(niter=300, gain=0.1, cycleniter=50, box_minors=10)   # calibrators (quality check only)
CAL_IMSIZE = 1024
CUTOUT_PX = 1024                # FITS kept per cleaned split: this many pixels around the peak

# Products of one image prefix, deliberately explicit.
TCLEAN_EXTS = ('image', 'model', 'psf', 'residual', 'sumwt', 'pb', 'mask',
               'image.pbcor', 'weight')
# the source list and the log are PyBDSF's, written by the catalog step beside the FITS. The
# _match files are no longer written; those of a session imaged before 2026-12-09 are cleared
FILE_EXTS = ('.fits', '_residual.fits', '.png', '_uv.npz', '_srl.csv', '.fits.pybdsf.log',
             '_match.fits', '_match_residual.fits', '_match_srl.csv', '_match.fits.pybdsf.log')


def remove_images(prefix):
    """Remove the CASA images of ``prefix``"""
    tables = []
    for ext in TCLEAN_EXTS:
        if os.path.exists(f'{prefix}.{ext}'):
            tables.append(f'{prefix}.{ext}')
    if tables:
        ctasks.rmtables(tables)


def clear_products(prefix):
    """Remove every image product of ``prefix``, CASA images and exported files"""
    remove_images(prefix)
    for ext in FILE_EXTS:
        if os.path.exists(prefix + ext):
            os.remove(prefix + ext)


def box_halfwidth(dec_deg):
    """Search-box half-width in arcsec at a declination"""
    north, south = BOX_DEC
    frac = (north - dec_deg) / (north - south)
    frac = min(max(frac, 0.0), 1.0)
    return BOX_ARCSEC[0] + frac * (BOX_ARCSEC[1] - BOX_ARCSEC[0])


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


def uv_points(u, v):
    """The distinct points of a uv track on a grid of UV_GRID megawavelengths:
    enough to draw the coverage, a few hundred points where the split has
    tens of thousands of rows. Returns (u, v)."""
    if len(u) == 0:
        return np.zeros(0), np.zeros(0)
    cells = np.unique(np.round(np.column_stack([u, v]) / UV_GRID), axis=0)
    return cells[:, 0] * UV_GRID, cells[:, 1] * UV_GRID


def save_uv(path, tracks):
    """Write the uv points of one split where the shortlist looks for them:
    the splits can be deleted once imaged, and its pages draw the coverage"""
    u, v = uv_points(tracks['u'], tracks['v'])
    np.savez(path, u=u.astype(np.float32), v=v.astype(np.float32))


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


def image_stats(path):
    """Robust rms, peak, its pixel and the most negative pixel of an image"""
    st = ctasks.imstat(path)
    return {'rms': float(st['medabsdevmed'][0]) * 1.4826,
            'peak': float(st['max'][0]),
            'peak_pixel': [int(st['maxpos'][0]), int(st['maxpos'][1])],
            'min': float(st['min'][0])}


def pixel_radec(path, x, y):
    """RA, Dec (deg) of a pixel, from the image's own coordinates"""
    with ms.open_image(path) as ia:
        ra, dec = ia.toworld([x, y, 0, 0], 'n')['numeric'][:2]
    return [float(np.degrees(ra) % 360), float(np.degrees(dec))]


def measured_beam(prefix, cell):
    """Minor and major axis (mas) and position angle (deg) of the beam"""
    half = max(int(BEAM_SEARCH_MAS / cell) + 2, 32)
    minor, major, pa = beam_widths(read_center(prefix + '.psf', half), cell)
    return [round(minor, 3), round(major, 3), round(pa, 1)]


def dirty_image(vis, field, prefix, cell, imsize):
    """Natural-weighted dirty image and PSF; returns their measurements"""
    ctasks.tclean(vis=vis, field=field, imagename=prefix, imsize=imsize, cell=f'{cell}mas',
                  niter=0, weighting='natural', deconvolver='hogbom', interactive=False,
                  savemodel='none')
    stats = image_stats(prefix + '.residual')
    stats['peak_radec'] = pixel_radec(prefix + '.residual', *stats['peak_pixel'])
    stats['beam'] = measured_beam(prefix, cell)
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
    # restoringbeam: we set the beam ourselves instead of taking tclean's fit.
    # These are snapshots, and a Gaussian fit to the dirty beam runs across its
    # neighboring peaks (the AIPS IMAGR help warns of the same for snapshots).
    # beam_widths() walks out from the peak to half maximum. Checked 2026-12-15
    # on 302 beams of BB435A and BB435O: within 25% of the measured half-maximum
    # area for 262, against 198 for tclean's fit. This clean makes the pictures,
    # the PyBDSF table and the calibrator check; nothing in it feeds a
    # detection, class, fitted flux or index.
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


def start_split(ctx, field, subband, split):
    """Dirty image of one split, its statistics recorded in the sources entry.
    The CASA images stay on disk for the cleans and finish_split. Returns the
    dirty image's measurements, or None when the split is skipped."""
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

    if is_cal:
        box = None
        imsize = CAL_IMSIZE
    else:
        box = box_halfwidth(split['dec'])
        imsize = int(ctools.synthesisutils().getOptimumSize(int(2000 * box / CELL_MAS)))
    cell = CELL_MAS
    dirty = dirty_image(vis, field, prefix, cell, imsize)
    rms = dirty['rms']
    x, y = dirty['peak_pixel']
    center = imsize // 2
    east, north = -(x - center) * cell, (y - center) * cell
    split.update(cell=cell, imsize=imsize, box_arcsec=box,
               beam=dirty['beam'],
               rms=rms, rms_ratio=rms / split['rms_natural'] if split.get('rms_natural') else None,
               peak=dirty['peak'], peak_snr=dirty['peak'] / rms, neg_peak_snr=-dirty['min'] / rms,
               peak_pixel=[x, y], peak_radec=dirty['peak_radec'],
               peak_offset_mas=[round(east, 2), round(north, 2)],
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
    grid they share; of the one band where only one was imaged. Returns its
    measurements, or None when none was. The CASA images stay on disk for
    finish_joint."""
    names = []
    for name in subbands:
        if name in dirty:
            names.append(name)
    if not names:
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
            'radec': made['peak_radec'], 'beam': made['beam'], 'cell': cell, 'imsize': imsize}


def fit_bands(ctx, subbands, source):
    """A point source fitted to the visibilities of each imaged band of a
    field (uvmodelfit), started at the brightest pixel of the joint image
    with the flux it has there, flux and position free. Returns {band:
    {'flux' (Jy), 'moved_mas' (where the fit ended, east and north of that
    pixel)}}, with None for a band whose fit failed."""
    east, north = source['offset_mas']
    fits = {}
    for name in source['bands']:
        split = subbands[name]
        got = uvfit.fit_point(ctx.path(split['path']), split['ra'], split['dec'], source['peak'], east, north,
                              workdir=ctx.path(layout.IMAGES))
        if got is None or not np.isfinite(got[0]):
            fits[name] = None
        else:
            fits[name] = {'flux': got[0], 'moved_mas': [got[1] - east, got[2] - north]}
    return fits


def finish_joint(ctx, field, subbands, source):
    """Clean the joint image of a detection at the source, keep a cutout of
    it (of the dirty image where nothing was detected), and remove its CASA
    images"""
    prefix_rel = layout.image_prefix(field, JOINT)
    prefix = ctx.path(prefix_rel)
    x, y = source['pixel']
    shown = 'residual'          # no clean yet: the dirty image
    if source['snr'] >= DETECT_SNR:
        vis = [ctx.path(subbands[name]['path']) for name in source['bands']]
        clean_source(vis, field, prefix, source['cell'], source['imsize'], source, source['pixel'], CLEAN, source['rms'])
        shown = 'image'
    source['cleaned'] = shown == 'image'
    source['cutout_blc'] = export_cutout(f'{prefix}.{shown}', f'{prefix}.fits', x, y)
    source['fits'] = f'{prefix_rel}.fits'
    remove_images(prefix)


def finish_split(ctx, field, subband, split, dirty):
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
    state = 'cleaned' if split['cleaned'] else 'dirty'
    if split['cleaned'] and not split['clean_ok']:
        state = 'clean failed'
    title = (f'{ctx.session_name} {field} {subband}: peak {split["peak"] * 1e3:.2f} mJy '
             f'({split["peak_snr"]:.1f} sigma) at {split["offset_mas"]:.0f} mas; rms {rms * 1e6:.0f} uJy'
             + (f' (predicted {split["rms_natural"] * 1e6:.0f})' if split.get('rms_natural') else '')
             + f'; flagged {split["flagged"]:.0%}, {split["n_ant"]} antennas; {state}')
    tracks = uv_tracks(ctx.path(split['path']))
    plots.image_quicklook(read_plane(f'{prefix}.image'), read_center(f'{prefix}.psf', 128), split['cell'],
                          (x, y), f'{prefix}.png', beam=dirty['beam'], uv=tracks, title=title)
    save_uv(ctx.path(layout.uv_file(field, subband)), tracks)
    split['png'] = f'{prefix_rel}.png'
    split['image_prefix'] = prefix_rel
    remove_images(prefix)
    return (f'{field}/{subband}: {split["imsize"]} px at {split["cell"]} mas, peak {split["peak"] * 1e3:.2f} mJy '
            f'({split["peak_snr"]:.1f} sigma) at {split["offset_mas"]:.0f} mas, '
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
        for subband, split in subbands.items():
            made = start_split(ctx, field, subband, split)
            if made is None:
                print(f'[imaging] {field}/{subband}: skipped, {split["skipped"]}')
                continue
            dirty[subband] = made
        source = None
        if science:
            source = joint_image(ctx, field, subbands, dirty)
            ctx.detections[field] = source
        if source is not None:
            source['fit'] = fit_bands(ctx, subbands, source)
            finish_joint(ctx, field, subbands, source)
            print(f'[imaging] {field}: {source_line(subbands, source)}')
        for subband, made in dirty.items():
            split = subbands[subband]
            pixel = None
            if not science:
                pixel = split['peak_pixel']         # a calibrator is always cleaned, at its peak
            elif source['snr'] >= DETECT_SNR:
                pixel = source['pixel']
            if pixel is not None:
                split.update(clean_split(ctx, field, subband, split, made, pixel))
            line = finish_split(ctx, field, subband, split, made)
            print(f'[imaging] {line}')
        ctx.save()


def source_line(subbands, source):
    """What the joint image and the fits gave for one field, for the log"""
    text = (f'{"+".join(source["bands"])} image, {source["snr"]:.1f} sigma at '
            f'{np.hypot(*source["offset_mas"]):.0f} mas, rms {source["rms"] * 1e6:.0f} uJy')
    if source['snr'] < DETECT_SNR:
        text += ', nothing found'
    for name, fit in source['fit'].items():
        if fit is None:
            text += f'; {name} fit failed'
        else:
            text += f'; {name} fit {fit["flux"] * 1e3:.2f} mJy, {fit["flux"] / subbands[name]["rms"]:.1f} sigma'
    return text
