"""Plots of the images: the per-split quicklook and the catalog step's
detections sheet, rms check and peak histograms."""

import numpy as np

from .style import mpl, ant_color, LOWER, UPPER


def beam_patch(beam, xy, color):
    """The measured beam (minor, major, sky PA) as an ellipse in a panel
    whose x is east and y is north: the major axis points PA east of north"""
    from matplotlib.patches import Ellipse
    minor, major, pa = beam
    return Ellipse(xy, width=major, height=minor, angle=90 - pa, fill=False, ec=color, lw=1.2)


def uv_panel(ax, uv, beam=None):
    """uv coverage of one split: both conjugates, coloured by the outer
    antenna and labelled once per baseline, with the beam's long axis dashed
    through the origin (the direction with the least coverage)"""
    u, v, a1, a2, names = uv['u'], uv['v'], uv['a1'], uv['a2'], uv['names']
    lim = 1.08 * max(float(np.abs(u).max()), float(np.abs(v).max()), 1e-6)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            m = (a1 == i) & (a2 == j)
            if not m.any():
                continue
            color = ant_color(j)
            ax.plot(np.r_[u[m], -u[m]], np.r_[v[m], -v[m]], '.', ms=2, color=color, alpha=0.7)
            k = int(np.argmax(np.hypot(u[m], v[m])))
            ax.annotate(f'{names[i]}-{names[j]}', (u[m][k], v[m][k]), xytext=(3, 3),
                        textcoords='offset points', fontsize=6.5, color=color)
    if beam:
        d = np.radians(beam[2])
        ax.plot([-lim * np.sin(d), lim * np.sin(d)], [-lim * np.cos(d), lim * np.cos(d)], '--',
                color='#1a1a1a', lw=0.8, alpha=0.6)
    ax.set_xlim(lim, -lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('u (Mλ)')
    ax.set_ylabel('v (Mλ)')
    ax.set_title(f'uv coverage, {len(u)} unflagged rows' + (', beam long axis dashed' if beam else ''), fontsize=9)


def image_quicklook(image, psf, cell_mas, peak_xy, out, beam=None, uv=None, title=None, box_px=96):
    """Four panels: the whole box block-max downsampled with the peak boxed
    and the phase centre ringed; the image around its peak at native
    resolution with the phase centre ringed and the beam drawn in the
    corner; the PSF at the same scale with the measured beam over it; and
    the uv coverage. East is left. The cell is a third of the beam minor
    axis, so the zoom is kept small."""
    plt = mpl()
    n = image.shape[0]
    c = n // 2
    px, py = peak_xy
    h = box_px // 2
    x0, x1 = max(px - h, 0), min(px + h, n)
    y0, y1 = max(py - h, 0), min(py + h, n)
    cut = image[y0:y1, x0:x1] * 1e3
    pc = psf.shape[0] // 2
    hp = min(h, pc)
    psf_cut = psf[pc - hp:pc + hp + 1, pc - hp:pc + hp + 1]
    k = max(n // 400, 1)
    m = (n // k) * k
    blocks = image[:m, :m].reshape(m // k, k, m // k, k).max(axis=(1, 3)) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.2))
    ax_field, ax_zoom, ax_psf, ax_uv = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    ax_field.imshow(blocks, origin='lower', cmap='inferno',
                    extent=[c * cell_mas, (c - m) * cell_mas, -c * cell_mas, (m - c) * cell_mas])
    ax_field.plot((c - px) * cell_mas, (py - c) * cell_mas, 's', mfc='none', mec='cyan', ms=12)
    ax_field.plot(0, 0, 'o', mfc='none', mec='cyan', ms=9, mew=1.0)
    ax_field.set_title(f'whole box, block max over {k} px', fontsize=9)
    ax_field.set_xlabel('mas east of the phase centre')
    ax_field.set_ylabel('mas north')

    vmax = float(np.nanmax(cut))
    extent = [(c - x0) * cell_mas, (c - x1) * cell_mas, (y0 - c) * cell_mas, (y1 - c) * cell_mas]
    ax_zoom.imshow(cut, origin='lower', cmap='inferno', vmin=-0.3 * vmax, vmax=vmax, extent=extent)
    ax_zoom.plot(0, 0, 'o', mfc='none', mec='cyan', ms=22, mew=1.2)
    ax_zoom.set_xlim(extent[0], extent[1])
    ax_zoom.set_ylim(extent[2], extent[3])
    if beam:
        corner = (extent[0] - 0.14 * (extent[0] - extent[1]), extent[2] + 0.14 * (extent[3] - extent[2]))
        ax_zoom.add_patch(beam_patch(beam, corner, 'white'))
    ax_zoom.set_title(f'around the peak (mJy), {box_px} px', fontsize=9)
    ax_zoom.set_xlabel('mas east of the phase centre')

    ax_psf.imshow(psf_cut, origin='lower', cmap='RdBu_r', vmin=-1, vmax=1,
                  extent=[hp * cell_mas, -hp * cell_mas, -hp * cell_mas, hp * cell_mas])
    if beam:
        ax_psf.add_patch(beam_patch(beam, (0, 0), '#1a1a1a'))
    ax_psf.set_title('PSF at the same scale' + (', measured beam drawn' if beam else ''), fontsize=9)
    ax_psf.set_xlabel('mas')
    ax_psf.set_ylabel('mas')

    if uv:
        uv_panel(ax_uv, uv, beam)
    else:
        ax_uv.set_axis_off()
    if title:
        fig.suptitle(title, fontsize=9, wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def detections_sheet(panels, out, title=None, box_px=96):
    """A grid of cutouts around the peak of each detected or marginal split,
    read from the cutout FITS, with the beam drawn in the corner;
    ``panels`` = [{'fits', 'cell', 'peak', 'beam', 'label'}]"""
    if not panels:
        return None
    plt = mpl()
    from astropy.io import fits as pyfits
    ncol = min(4, len(panels))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, p in zip(axes.ravel(), panels):
        data = np.squeeze(pyfits.getdata(p['fits']))
        x, y = p['peak']
        h = box_px // 2
        x0, x1 = max(x - h, 0), min(x + h, data.shape[1])
        y0, y1 = max(y - h, 0), min(y + h, data.shape[0])
        cut = data[y0:y1, x0:x1] * 1e3
        ax.set_axis_on()
        ax.grid(False)
        extent = [(x - x0) * p['cell'], (x - x1) * p['cell'], (y0 - y) * p['cell'], (y1 - y) * p['cell']]
        ax.imshow(cut, origin='lower', cmap='inferno', extent=extent)
        if p.get('beam'):
            corner = (extent[0] - 0.16 * (extent[0] - extent[1]), extent[2] + 0.16 * (extent[3] - extent[2]))
            ax.add_patch(beam_patch(p['beam'], corner, 'white'))
        ax.set_title(p['label'], fontsize=8)
        ax.set_xlabel('mas east of the peak', fontsize=7)
        ax.tick_params(labelsize=7)
    fig.suptitle(title or 'Detections', fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def rms_check(points, out, title=None):
    """Dirty-image rms against the rms predicted from the visibilities, one
    point per science split; ``points`` = [(field, subband, predicted, measured, class)]"""
    if not points:
        return None
    plt = mpl()
    colors = {'lower': LOWER, 'upper': UPPER}
    fig, ax = plt.subplots(figsize=(6, 5.6))
    for field, sb, pred, rms, kind in points:
        color = colors.get(sb, '#444444')
        ax.plot(pred * 1e6, rms * 1e6, 'o', ms=4, color=color, mfc=color if kind != 'none' else 'none')
        if abs(rms / pred - 1) > 0.25:
            ax.annotate(f'{field} {sb}', (pred * 1e6, rms * 1e6), xytext=(4, 2),
                        textcoords='offset points', fontsize=7)
    lo = min(min(p[2], p[3]) for p in points) * 1e6 * 0.8
    hi = max(max(p[2], p[3]) for p in points) * 1e6 * 1.25
    ax.plot([lo, hi], [lo, hi], color='#1a1a1a', lw=0.8, alpha=0.6)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('predicted natural-weighting rms (uJy)')
    ax.set_ylabel('dirty-image robust rms (uJy)')
    handles = [plt.Line2D([], [], marker='o', ls='', color=LOWER, label='lower'),
               plt.Line2D([], [], marker='o', ls='', color=UPPER, label='upper'),
               plt.Line2D([], [], marker='o', ls='', color='#444444', mfc='none', label='nothing detected')]
    ax.legend(handles=handles, frameon=False, fontsize=8)
    ax.set_title(title or 'rms check', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def snr_hist(pos, neg, out, clean_snr, detect_snr, title=None):
    """Histograms of the brightest and the most negative pixel (sign flipped)
    of every science image in units of its rms, with the two thresholds"""
    if not pos:
        return None
    plt = mpl()
    fig, ax = plt.subplots(figsize=(7, 4))
    top = max(max(pos), max(neg), detect_snr + 2)
    bins = np.arange(3.0, top + 0.5, 0.25)
    ax.hist(pos, bins=bins, histtype='step', lw=1.6, color=UPPER, label='brightest pixel')
    ax.hist(neg, bins=bins, histtype='step', lw=1.6, color=LOWER, label='most negative pixel, sign flipped')
    for value, name in ((clean_snr, 'cleaned from'), (detect_snr, 'detected from')):
        ax.axvline(value, color='#1a1a1a', lw=0.8, ls='--', alpha=0.6)
        ax.annotate(f'{name} {value:g}', (value, 1), xytext=(3, 0), textcoords='offset points',
                    xycoords=('data', 'axes fraction'), fontsize=7, va='top')
    ax.set_xlabel('peak / robust rms')
    ax.set_ylabel('images')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.set_title(title or 'Peaks', fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
