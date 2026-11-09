"""
Source finding on the primary images with PyBDSF

Per (source, subband) this will write the native PyBDSF source list and some
normalized data rows appended to a session catalog, for later sucking up into
a big table of candidates
"""

REQUIRES = ('imaging',)   # steps that must be complete before this one runs

import csv
import numpy as np
import bdsf

CATALOG = 'catalog.csv'   # workdir-relative

ROW_FIELDS = [
    'session', 'field', 'subband', 'freq_hz', 'pc_ra', 'pc_dec', 'rms',
    'detected', 'n_src', 'src_idx', 'ra', 'dec', 'ra_err', 'dec_err', 'peak',
    'peak_err', 'total', 'total_err', 'deconv_maj', 'deconv_min', 'deconv_pa',
    'offset_mas'
]


def run(ctx):
    rows = []
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field):
            continue
        for subband, src in subbands.items():
            if not src.get('fits'):
                print(f'[sourcefitting] {field}/{subband}: no image')
                continue
            rows.extend(_fit_one(ctx, src))

    out = ctx.path(CATALOG)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=ROW_FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'[sourcefitting] wrote {len(rows)} rows -> {out}')
    ctx.save()


def _fit_one(ctx, src):
    cfg = ctx.config
    field, subband = src['field'], src['subband']
    srl_rel = f'{src["image_prefix"]}_srl.csv'

    try:
        img = bdsf.process_image(
            ctx.path(src['fits']),
            thresh_isl=cfg.bdsf_thresh_isl,
            thresh_pix=cfg.bdsf_thresh_pix,
            mean_map='zero',
            rms_map=False,
            adaptive_rms_box=False,
            quiet=True
        )
    except ZeroDivisionError:
        # Saw this fire once from deep within PyBDSF
        return []  # no rows to append if it derped

    rms = float(np.mean(img.rms_arr))
    n_src = len(img.sources)

    base = {
        'session': ctx.session_id,
        'field': field,
        'subband': subband,
        'freq_hz': src['freq'],
        'pc_ra': src['ra'],
        'pc_dec': src['dec'],
        'rms': rms,
        'n_src': n_src
    }

    if n_src == 0:
        print(f'[sourcefitting] {field}/{subband} no detection')
        return [dict(
            base,
            detected=False,
            src_idx=None,
            **{k: None for k in ROW_FIELDS
               if k not in base and k not in ('detected', 'src_idx')}
        )]

    img.write_catalog(
        outfile=ctx.path(srl_rel),
        format='csv',
        catalog_type='srl',
        clobber=True
    )
    src['srl'] = srl_rel

    rows = []
    for i, s in enumerate(img.sources):
        ra, dec = s.posn_sky_centroid
        rows.append(dict(
            base,
            detected=True,
            src_idx=i,
            ra=float(ra),
            dec=float(dec),
            ra_err=float(s.posn_sky_centroidE[0]),
            dec_err=float(s.posn_sky_centroidE[1]),
            peak=float(s.peak_flux_max),
            peak_err=float(s.peak_flux_maxE),
            total=float(s.total_flux),
            total_err=float(s.total_fluxE),
            deconv_maj=float(s.deconv_size_sky[0]),
            deconv_min=float(s.deconv_size_sky[1]),
            deconv_pa=float(s.deconv_size_sky[2]),
            offset_mas=_sep_mas(src['ra'], src['dec'], ra, dec),
        ))
    print(f'[sourcefitting] {field}/{subband}: {n_src} sources')
    return rows


def _sep_mas(ra1, dec1, ra2, dec2):
    """Angular sep, small angle approx, no biggie"""
    dra = (ra2 - ra1) * np.cos(np.radians(dec1))
    ddec = dec2 - dec1
    return float(np.hypot(dra, ddec) * 3.6e6)
