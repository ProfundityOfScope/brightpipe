"""
Fermi association of a session's candidates: for each detected or marginal
field the nearest 4FGL source, the error-normalized offset inside its 68%
ellipse, and the likelihood ratio in the form used in this project (the
count normalization 374 S^-1.2088 and the 68%-ellipse convention are open
questions, see docs).

    python -m brightpipe.association <session_dir> <4FGL.fits> [--selected <table.fits>]
                                     [--min-lr 5] [--min-snr 10] [--max-dn 3]

Reads catalog/catalog_fields.csv, writes catalog/associations.csv and prints
it.

It also accounts for the phase centers. The sample was selected as the VLASS
sources inside a Fermi 95% ellipse, but the key files were built by another
rule: one pointing per bright VLASS source, a phase center on every VLASS
source within CIRCLE_ARCMIN of the pointing, taken faint to bright and
skipping any within SKIP_ARCSEC of one already taken. So a scheduled center
can lie outside its ellipse, and a selected source can have no center. Every
scheduled center is drawn in its ellipse (plots/) and listed in
catalog/selection.csv; ``--selected`` (the selection's own table of sources,
RA and DEC in degrees and optionally Vname) adds the sources left without one.
"""

import os
import csv
import argparse

import numpy as np

from . import layout, plots, schedule

COUNT_NORM = 374.0      # background counts per sr above S Jy: COUNT_NORM * S ** COUNT_SLOPE
COUNT_SLOPE = -1.2088
CIRCLE_ARCMIN = 5.04    # the key-file builder gave every VLASS source this close to a pointing a phase center
SKIP_ARCSEC = 15.0      # and skipped a source this close to one that already had a center
SAME_ARCSEC = 2.0       # a selected source and a phase center this close are the same source
SELECTION_COLUMNS = ['fermi', 'pointing', 'field', 'vlass', 'ra', 'dec', 'status', 'ellipse_dist',
                     'off_axis_arcmin', 'on_disk', 'class']


def mahalanobis(assoc, fermi_center, semi_major, semi_minor, pos_angle):
    """Error-normalized distance of ``assoc`` inside the Fermi ellipse"""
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
    fermi = Table.read(fermi_path, hdu=1)
    fermi_coords = SkyCoord(fermi['RAJ2000'], fermi['DEJ2000'])
    rows = []
    with open(fields_csv, newline='', encoding='utf-8') as f:
        for field in csv.DictReader(f):
            if field['class'] not in ('detected', 'marginal'):
                continue
            center = SkyCoord(float(field['pc_ra']), float(field['pc_dec']), unit='deg')
            i = int(np.argmin(center.separation(fermi_coords).deg))
            dn = mahalanobis(center, fermi_coords[i], fermi['Conf_68_SemiMajor'][i],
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


def ellipse(fermi, i, level):
    """((semi-major, semi-minor) in degrees, position angle) of a 4FGL
    source at ``level`` (68 or 95), or None when the catalog has none"""
    values = []
    for key in ('SemiMajor', 'SemiMinor', 'PosAng'):
        column = f'Conf_{level}_{key}'
        if column not in fermi.colnames:
            return None
        values.append(float(fermi[column][i]))
    if not np.all(np.isfinite(values)) or values[0] <= 0:
        return None
    return values


def ellipse_distance(coord, fermi, i, fermi_coords):
    """Distance from 4FGL source ``i`` in units of its 95% ellipse (under 1
    is inside), or None when the catalog has no ellipse for it"""
    conf = ellipse(fermi, i, 95)
    if conf is None:
        return None
    return mahalanobis(coord, fermi_coords[i], conf[0], conf[1], conf[2])


def selection_panels(key_path, fields_csv, fermi_path, selected_path=None):
    """One panel per Fermi source the session pointed at: its 95% ellipse, the
    pointings, every scheduled phase center (inside the ellipse or not, in the
    data or not) and, given the selection's table, the sources inside the
    ellipse that have no phase center"""
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    fermi = Table.read(fermi_path, hdu=1)
    fermi_coords = SkyCoord(fermi['RAJ2000'], fermi['DEJ2000'])
    classes = {}
    with open(fields_csv, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            classes[schedule.normalize(row['field'])] = row['class']
    catalog = schedule.parse_key(key_path)['sources']
    panels = {}
    for field in schedule.fields_from_key(key_path).values():
        if field['role'] != schedule.SCIENCE or field['ra'] is None:
            continue
        pointing = catalog.get(field['pointing'])
        if pointing is None or pointing['ra'] is None:
            pointing = field
        at = SkyCoord(pointing['ra'], pointing['dec'], unit='deg')
        i = int(np.argmin(at.separation(fermi_coords).deg))
        if i not in panels:
            panels[i] = {'name': str(fermi['Source_Name'][i]).strip(), 'ra': float(fermi['RAJ2000'][i]),
                         'dec': float(fermi['DEJ2000'][i]), 'conf95': ellipse(fermi, i, 95),
                         'pointings': [], 'centers': [], 'missed': []}
        panel = panels[i]
        known = [p[0] for p in panel['pointings']]
        if field['pointing'] not in known:
            panel['pointings'].append((field['pointing'], pointing['ra'], pointing['dec']))
        name = schedule.normalize(field['name'])
        dist = ellipse_distance(SkyCoord(field['ra'], field['dec'], unit='deg'), fermi, i, fermi_coords)
        panel['centers'].append({'name': name, 'pointing': field['pointing'], 'ra': field['ra'],
                                 'dec': field['dec'], 'vlass': field['vlass'] or '', 'ellipse_dist': dist,
                                 'inside': dist is not None and dist <= 1.0,
                                 'off_axis_arcmin': field['pointing_offset_arcmin'],
                                 'on_disk': name in classes, 'class': classes.get(name, '')})
    if selected_path:
        chosen = Table.read(selected_path)
        chosen_coords = SkyCoord(chosen['RA'], chosen['DEC'], unit='deg')
        for i, panel in panels.items():
            centers = SkyCoord([c['ra'] for c in panel['centers']], [c['dec'] for c in panel['centers']], unit='deg')
            aims = SkyCoord([p[1] for p in panel['pointings']], [p[2] for p in panel['pointings']], unit='deg')
            for k in np.where(chosen_coords.separation(fermi_coords[i]).deg < 1.0)[0]:
                dist = ellipse_distance(chosen_coords[k], fermi, i, fermi_coords)
                if dist is None or dist > 1.0:
                    continue
                seps = chosen_coords[k].separation(centers).arcsec
                nearest = int(np.argmin(seps))
                if seps[nearest] < SAME_ARCSEC:
                    continue
                vlass = str(chosen['Vname'][k]).strip() if 'Vname' in chosen.colnames else ''
                panel['missed'].append({'vlass': vlass, 'ra': float(chosen_coords[k].ra.deg),
                                        'dec': float(chosen_coords[k].dec.deg), 'ellipse_dist': dist,
                                        'beside': panel['centers'][nearest]['name'] if seps[nearest] < SKIP_ARCSEC else '',
                                        'off_axis_arcmin': float(chosen_coords[k].separation(aims).arcmin.min())})
    return sorted(panels.values(), key=lambda p: p['ra'])


def selection_rows(panels):
    """The sheet as a table: a row per scheduled phase center, then a row per
    selected source that has none"""
    rows = []
    for panel in panels:
        for c in panel['centers']:
            rows.append({'fermi': panel['name'], 'pointing': c['pointing'], 'field': c['name'], 'vlass': c['vlass'],
                         'ra': round(c['ra'], 7), 'dec': round(c['dec'], 7),
                         'status': 'inside the ellipse' if c['inside'] else 'outside the ellipse',
                         'ellipse_dist': None if c['ellipse_dist'] is None else round(c['ellipse_dist'], 3),
                         'off_axis_arcmin': c['off_axis_arcmin'], 'on_disk': c['on_disk'], 'class': c['class']})
        for m in panel['missed']:
            status = 'no phase center'
            if m['beside']:
                status = f"no phase center: beside {m['beside']}"
            elif m['off_axis_arcmin'] > CIRCLE_ARCMIN:
                status = 'no phase center: beyond the circle'
            rows.append({'fermi': panel['name'], 'pointing': '', 'field': '', 'vlass': m['vlass'],
                         'ra': round(m['ra'], 7), 'dec': round(m['dec'], 7), 'status': status,
                         'ellipse_dist': round(m['ellipse_dist'], 3),
                         'off_axis_arcmin': round(m['off_axis_arcmin'], 3), 'on_disk': False, 'class': ''})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('session_dir')
    parser.add_argument('fermi', help='4FGL catalog FITS')
    parser.add_argument('--selected', help='FITS table of the sources the selection chose (RA, DEC in degrees, '
                        'optional Vname); the ones with no phase center are marked')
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
    session = os.path.basename(os.path.normpath(args.session_dir))
    try:
        key_path = schedule.find_key(os.path.join(args.session_dir, layout.INPUT))
    except FileNotFoundError:
        print(f'no key file in {layout.INPUT}/: the phase centers are not accounted for')
        return rows
    panels = selection_panels(key_path, fields_csv, args.fermi, args.selected)
    listed = selection_rows(panels)
    out = os.path.join(args.session_dir, layout.CATALOG, 'selection.csv')
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SELECTION_COLUMNS)
        w.writeheader()
        w.writerows(listed)
    centers = [r for r in listed if r['field']]
    missed = [r for r in listed if not r['field']]
    n_inside = sum(r['status'] == 'inside the ellipse' for r in centers)
    line = (f'{len(centers)} scheduled phase centers on {len(panels)} Fermi sources: {n_inside} inside their ellipse, '
            f'{len(centers) - n_inside} outside; {sum(r["on_disk"] for r in centers)} in the data')
    if args.selected:
        line += f'; {len(missed)} selected sources have no phase center'
    print(f'{line} -> {os.path.relpath(out, args.session_dir)}')
    sheet = os.path.join(args.session_dir, layout.plot('fermi', 'association'))
    os.makedirs(os.path.dirname(sheet), exist_ok=True)
    made = plots.fermi_sheet(panels, sheet, CIRCLE_ARCMIN, with_selected=bool(args.selected),
                             title=f'{session}: scheduled phase centers and the Fermi ellipses they were selected in')
    if made:
        print(f'[plots] {os.path.relpath(made, args.session_dir)}')
    return rows


if __name__ == '__main__':
    main()
