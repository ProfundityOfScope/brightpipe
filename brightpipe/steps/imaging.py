"""Make some quick lightly cleaned images"""

REQUIRES = ('applysplit',)   # steps that must be complete before this one runs

import os
import casatasks as ctasks

from .. import helpers

# tclean products to clear before re-imaging a prefix. Deliberately explicit:
# a glob on prefix.* would also catch the split MS sitting next to them.
TCLEAN_EXTS = ('image', 'model', 'psf', 'residual', 'sumwt', 'pb', 'mask',
               'image.pbcor', 'weight')


def run(ctx):
    cfg = ctx.config

    for field, subbands in ctx.sources.items():
        for subband, src in subbands.items():

            if src.get('duplicate_of'):
                print(f'[imaging] {field}/{subband}: duplicate phase center of '
                      f'{src["duplicate_of"]}, skipped')
                continue
            if src['cell'] is None or src['flagged'] > cfg.max_flag_frac:
                print(f'[imaging] {field}/{subband}: too many flags')
                continue

            prefix_rel = os.path.join(src['dir'], field)
            prefix = ctx.path(prefix_rel)

            # tclean never overwrites: left in place, existing products make
            # it increment the image name and exportfits below would then
            # export the stale image.
            old = [f'{prefix}.{ext}' for ext in TCLEAN_EXTS
                   if os.path.exists(f'{prefix}.{ext}')]
            if old:
                ctasks.rmtables(old)

            ctasks.tclean(
                vis=ctx.path(src['path']),
                field=field,
                imagename=prefix,
                cell=src['cell'],
                imsize=src['imsize'],
                savemodel='none',
                **cfg.imaging_params
            )

            ctasks.exportfits(
                imagename=f'{prefix}.image',
                fitsimage=f'{prefix}.fits',
                overwrite=True
            )
            ctasks.exportfits(
                imagename=f'{prefix}.residual',
                fitsimage=f'{prefix}_residual.fits',
                overwrite=True
            )
            src['image_prefix'] = prefix_rel
            src['fits'] = f'{prefix_rel}.fits'
            src['residual'] = f'{prefix_rel}_residual.fits'

            helpers.quicklook_png(ctx.path(src['fits']), f'{prefix}.png')
    ctx.save()
