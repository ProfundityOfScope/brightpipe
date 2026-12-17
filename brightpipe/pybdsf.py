"""
PyBDSF on the cleaned image of a science split, for the component columns
of catalog.ecsv. Nothing reported of a source comes from here: the flux of a
source is the fit to its visibilities (imaging.fit_band). PyBDSF is
optional; without it the rows say so.
"""

import os
try:
    import bdsf
except ImportError:       # optional
    bdsf = None

from . import tables
from .catalog_columns import SPLIT_COLUMNS

FIT_BOX_MAJORS = 2        # half-size of the PyBDSF box around the peak, in beam major axes (the restored blob)
THRESH_PIX = 5.0          # PyBDSF pixel and island thresholds, in the fixed rms
THRESH_ISL = 3.0
FLAG_MAXSIZE_FWHM = 0.2   # PyBDSF drops a Gaussian whose ellipse at this fraction of its FWHM leaves the
                          # island; the beam's FWHM spans several comb teeth, so the default 0.5 drops every fit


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
        return [tables.row(SPLIT_COLUMNS, base, note='PyBDSF not installed')]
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
        return [tables.row(SPLIT_COLUMNS, base, note=note)]
    finally:
        log = name + '.pybdsf.log'      # PyBDSF appends to it on every run and writes the folder's full path into it
        if os.path.exists(log):
            os.remove(log)
        os.chdir(here)
    base['n_src'] = n_src
    if n_src == 0:
        return [tables.row(SPLIT_COLUMNS, base, note='no PyBDSF component in the box')]
    split['srl'] = srl_rel
    rows = []
    for i, found in enumerate(img.sources):
        ra, dec = found.posn_sky_centroid
        rows.append(tables.row(SPLIT_COLUMNS, base, src_idx=i, ra=float(ra), dec=float(dec),
                         ra_err=float(found.posn_sky_centroidE[0]), dec_err=float(found.posn_sky_centroidE[1]),
                         fit_peak=float(found.peak_flux_max), fit_peak_err=float(found.peak_flux_maxE),
                         total=float(found.total_flux), total_err=float(found.total_fluxE),
                         deconv_maj=float(found.deconv_size_sky[0]), deconv_min=float(found.deconv_size_sky[1]),
                         deconv_pa=float(found.deconv_size_sky[2])))
    return rows
