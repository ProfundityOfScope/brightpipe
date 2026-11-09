# CASA touching utilities

import os
import json
from contextlib import contextmanager
import numpy as np

import casatasks as ctasks
import casatools as ctools

FLAGREPORT = 'work/support/flagreport.json'   # workdir-relative


@contextmanager
def open_msmd(vis):
    """``with open_msmd(vis) as msmd:`` - casatools' msmetadata has no
    context protocol of its own; this closes it whatever happens."""
    msmd = ctools.msmetadata()
    msmd.open(vis)
    try:
        yield msmd
    finally:
        msmd.close()


@contextmanager
def open_table(path, nomodify=True):
    """``with open_table(path) as tb:`` - same for the table tool."""
    tb = ctools.table()
    tb.open(path, nomodify=nomodify)
    try:
        yield tb
    finally:
        tb.close()


def flag_summary(vis: str) -> dict:
    """Current flag fractions for the whole MS"""
    s = ctasks.flagdata(vis=vis, mode='summary')
    return {
        'total': float(s['flagged']/s['total']),
        'antenna': {str(k): float(v['flagged']/v['total'])
                    for k, v in s['antenna'].items()},
        'spw': {str(k): float(v['flagged']/v['total'])
                for k, v in s['spw'].items()},
        'scan': {str(k): float(v['flagged']/v['total'])
                 for k, v in s.get('scan', {}).items()},
        'field': {str(k): float(v['flagged']/v['total'])
                  for k, v in s.get('field', {}).items()},
    } if s else {}


def _read_flag_report(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding='utf-8') as f:
            history = json.load(f)
        return history if isinstance(history, list) else []
    except (json.JSONDecodeError, ValueError):
        return []


def _write_flag_history(path, history):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    os.replace(tmp, path)


def drop_flag_stages(ctx, stages):
    """Remove earlier report entries for ``stages`` (a step about to rerun
    calls this so the history stays one entry per stage)."""
    path = ctx.path(FLAGREPORT)
    history = [e for e in _read_flag_report(path) if e.get('stage') not in set(stages)]
    _write_flag_history(path, history)


def write_flag_report(ctx, stage, vis=None):
    """Append a tagged flag snapshot of ``vis`` (default: the session MS) to
    the report history, replacing an earlier entry of the same stage."""
    path = ctx.path(FLAGREPORT)
    entry = {'stage': stage, **flag_summary(vis or ctx.ms)}
    history = [e for e in _read_flag_report(path) if e.get('stage') != stage]
    history.append(entry)
    _write_flag_history(path, history)


def probe_cal_flags(ctx, stage):
    """Useful when you want to see what flags would come from a caltable"""
    vis = ctx.ms

    # Checkpoint the flag-state, apply flags only, report, put it all back
    ctasks.flagmanager(vis=vis, mode='save', versionname='pre_probe')
    try:
        ctasks.applycal(vis=vis, applymode='flagonly',
                        flagbackup=False, **ctx.apply_args())
        write_flag_report(ctx, stage)
    finally:
        ctasks.flagmanager(vis=vis, mode='restore', versionname='pre_probe')
        ctasks.flagmanager(vis=vis, mode='delete', versionname='pre_probe')


def flag_fraction(vis):
    """Fraction of data flagged in vis"""
    s = ctasks.flagdata(vis=vis, mode='summary')
    return float(s['flagged'] / s['total']) if s else -1.0


def quicklook_png(fits_path, out_path, cmap='inferno'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from astropy.io import fits as pyfits

    with pyfits.open(fits_path) as hdul:
        data = np.squeeze(hdul[0].data)

    vmin, vmax = np.percentile(data, [1, 99.8])

    fig = plt.figure(figsize=(4, 4), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(data, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_axis_off()
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def fermi_mahalanobis(assoc, fermi_center, semi_major, semi_minor, pos_angle):
    """This retreives the error_normalized distance inside of fermi thing"""
    d_east, d_north = fermi_center.spherical_offsets_to(assoc)
    theta = np.deg2rad(pos_angle)

    d_maj = d_east * np.sin(theta) + d_north * np.cos(theta)
    d_min = d_east * np.cos(theta) - d_north * np.sin(theta)
    n = np.sqrt((d_maj.deg/semi_major)**2 + (d_min.deg/semi_minor)**2)
    return float(n)


def scan_results(ctx, fermi_path):
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    from astropy.io import fits as pyfits

    def ebools(check):
        return '✅' if check else '❌'

    cfg = ctx.config
    dat = Table.read(fermi_path)
    scf = SkyCoord(dat['RAJ2000'], dat['DEJ2000'])

    results = {}
    for field, subbands in ctx.sources.items():
        if not ctx.is_science(field):
            continue

        # --- Prep some fermi stuff (phase center is the same for all subbands)
        first = next(iter(subbands.values()))
        scv = SkyCoord(first['ra'], first['dec'], unit='deg')
        seps = scv.separation(scf).deg
        mind = np.argmin(seps)

        fname = dat['Source_Name'][mind]
        smaj68 = dat['Conf_68_SemiMajor'][mind]
        smin68 = dat['Conf_68_SemiMinor'][mind]
        pa68 = dat['Conf_68_PosAng'][mind]
        scm = scf[mind]
        mahal = fermi_mahalanobis(scv, scm, smaj68, smin68, pa68)

        info = ctx.field_info(field) or {}
        pname = info.get('pointing', field)   # group phase centers by pointing
        cname = field
        if pname not in results:
            results[pname] = {}
            results[pname]['fermi'] = fname
            results[pname]['mahal'] = mahal
            results[pname]['pcenters'] = {}

        # --- actually iterate
        for subband, src in subbands.items():
            # imaging skips heavily flagged subbands and leaves these None
            if not src.get('fits') or not src.get('residual'):
                continue
            fits_path = ctx.path(src['fits'])
            if not os.path.exists(fits_path):
                continue

            data = np.squeeze(pyfits.getdata(fits_path))
            background = np.squeeze(pyfits.getdata(ctx.path(src['residual'])))

            rms = np.sqrt(np.mean(background**2))
            peak = np.max(data)
            snr = peak/rms

            LR = np.exp(-mahal**2/2) / (374 * peak**-1.2088 * np.deg2rad(smaj68) * np.deg2rad(smin68) / 2)

            results[pname]['pcenters'].setdefault(cname, {})
            results[pname]['pcenters'][cname][subband] = {
                'peak': peak,
                'rms': rms,
                'snr': snr,
                'lr': LR
            }

    min_snr = 10
    min_lr = 5
    candidate_count = 0
    for pname in results:
        pcenters = results[pname]['pcenters']
        dh = results[pname]['mahal']

        print(pname, results[pname]['fermi'])
        found_something = False
        for cname, cntr in pcenters.items():
            cells = [f'\t{cname}', f'DN={dh:6.4f}{ebools(dh < 3)}']
            for subband in cfg.subbands:
                r = cntr.get(subband)
                if r is None:
                    cells.append(f'{subband}: no image')
                    continue
                cells.append(f'SNR={r["snr"]:6.2f}{ebools(r["snr"] > min_snr)}')
                cells.append(f'LR={r["lr"]:6.2f}{ebools(r["lr"] > min_lr)}')
            print(' | '.join(cells))

            if any(r['lr'] > min_lr for r in cntr.values()):
                found_something = True

        if found_something:
            candidate_count += 1

    print('Found', candidate_count, 'candidates from', len(results))
    return results
