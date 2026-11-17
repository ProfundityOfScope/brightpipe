"""
Fermi association of a session's candidates: for each detected or marginal
field the nearest 4FGL source, the error-normalised offset inside its 68%
ellipse, and the likelihood ratio in the form used in this project (the
count normalisation 374 S^-1.2088 and the 68%-ellipse convention are open
questions, see docs).

    python -m brightpipe.association <session_dir> <4FGL.fits> [--min-lr 5] [--min-snr 10] [--max-dn 3]

Reads catalog/catalog_fields.csv, writes catalog/associations.csv and prints it.
"""

import os
import csv
import argparse

import numpy as np

from . import layout

COUNT_NORM = 374.0      # background counts per sr above S Jy: COUNT_NORM * S ** COUNT_SLOPE
COUNT_SLOPE = -1.2088


def mahalanobis(assoc, fermi_center, semi_major, semi_minor, pos_angle):
    """Error-normalised distance of ``assoc`` inside the Fermi ellipse"""
    d_east, d_north = fermi_center.spherical_offsets_to(assoc)
    theta = np.deg2rad(pos_angle)
    d_maj = d_east * np.sin(theta) + d_north * np.cos(theta)
    d_min = d_east * np.cos(theta) - d_north * np.sin(theta)
    return float(np.sqrt((d_maj.deg / semi_major) ** 2 + (d_min.deg / semi_minor) ** 2))


def likelihood_ratio(peak_jy, dn, semi_major_deg, semi_minor_deg):
    density = COUNT_NORM * peak_jy ** COUNT_SLOPE * np.deg2rad(semi_major_deg) * np.deg2rad(semi_minor_deg) / 2
    return float(np.exp(-dn ** 2 / 2) / density)


def associate(fields_csv, fermi_path):
    """One row per detected or marginal field with its nearest 4FGL source"""
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    fermi = Table.read(fermi_path)
    fermi_coords = SkyCoord(fermi['RAJ2000'], fermi['DEJ2000'])
    rows = []
    with open(fields_csv, newline='', encoding='utf-8') as f:
        for field in csv.DictReader(f):
            if field['class'] not in ('detected', 'marginal'):
                continue
            centre = SkyCoord(float(field['pc_ra']), float(field['pc_dec']), unit='deg')
            i = int(np.argmin(centre.separation(fermi_coords).deg))
            dn = mahalanobis(centre, fermi_coords[i], fermi['Conf_68_SemiMajor'][i],
                             fermi['Conf_68_SemiMinor'][i], fermi['Conf_68_PosAng'][i])
            peaks = [float(field[k]) for k in ('lower_peak', 'upper_peak') if field[k]]
            snrs = [float(field[k]) for k in ('lower_peak_snr', 'upper_peak_snr') if field[k]]
            peak = max(peaks) if peaks else 0.0
            rows.append({'field': field['field'], 'candidate_id': field['candidate_id'],
                         'is_primary': field['is_primary'], 'class': field['class'],
                         'fermi': str(fermi['Source_Name'][i]), 'dn': round(dn, 3),
                         'peak_mjy': round(peak * 1e3, 3), 'snr': round(max(snrs), 1) if snrs else None,
                         'lr': round(likelihood_ratio(peak, dn, fermi['Conf_68_SemiMajor'][i],
                                                      fermi['Conf_68_SemiMinor'][i]), 3) if peak else None})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('session_dir')
    parser.add_argument('fermi', help='4FGL catalog FITS')
    parser.add_argument('--min-lr', type=float, default=5.0)
    parser.add_argument('--min-snr', type=float, default=10.0)
    parser.add_argument('--max-dn', type=float, default=3.0)
    args = parser.parse_args(argv)
    fields_csv = os.path.join(args.session_dir, layout.CATALOG, 'catalog_fields.csv')
    rows = associate(fields_csv, args.fermi)
    out = os.path.join(args.session_dir, layout.CATALOG, 'associations.csv')
    columns = ['field', 'candidate_id', 'is_primary', 'class', 'fermi', 'dn', 'peak_mjy', 'snr', 'lr', 'passes']
    n_pass = 0
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            r['passes'] = bool(r['lr'] and r['lr'] > args.min_lr and r['snr'] and r['snr'] > args.min_snr
                               and r['dn'] < args.max_dn)
            n_pass += r['passes']
            w.writerow(r)
            print(f"{r['field']:10} {r['class']:8} {r['fermi']:20} DN={r['dn']:5.2f} "
                  f"peak={r['peak_mjy']:7.2f} mJy SNR={r['snr'] or 0:5.1f} LR={r['lr'] or 0:7.2f} "
                  f"{'pass' if r['passes'] else ''}")
    print(f'{n_pass} of {len(rows)} candidates pass (LR > {args.min_lr}, SNR > {args.min_snr}, '
          f'DN < {args.max_dn}) -> {os.path.relpath(out, args.session_dir)}')
    return rows


if __name__ == '__main__':
    main()
