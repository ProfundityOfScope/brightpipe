"""
Fermi association of a session's candidates: for each field with a detection
or candidate the nearest 4FGL source, the offset n in units of its position
error, and a likelihood ratio of the 2LAC form (Ackermann et al. 2011, eq. 2):

    LR = exp(-n^2 / 2) / (rho(>S) * A95)

The position error is the 95% ellipse divided by 2.4477. rho(>S) is the
density of compact background sources brighter than the candidate and A95
the area of the 95% ellipse, so rho * A95 is the number of chance sources
expected inside the ellipse. rho comes from the counts of Schinzel et al.
2017, extrapolated far below the fluxes they were fitted at (see COUNT_NORM).
The same ratio in the form of that paper, which counts the chance sources in
the disk through the candidate, is written beside it as ``lr_disk``. No
threshold is set on either.

The ``association`` step runs this at the end of the pipeline against the
packaged tables (``config.fermi_catalog`` names another Fermi catalog). By
hand, to try a catalog without touching the config:

    python -m brightpipe.association <session_dir> [--fermi <catalog.fits>] [--selected <table.fits>]

Reads catalog/catalog_fields.csv, writes catalog/associations.csv and prints
it; with a key file in input/ it also draws plots/ ``associations``, a panel
per scored field with the terms of its ratio.

It also accounts for the phase centers. The sample was selected as the VLASS
sources inside a Fermi 95% ellipse, but the key files were built by another
rule: one pointing per bright VLASS source, a phase center on every VLASS
source within CIRCLE_ARCMIN of the pointing, taken faint to bright and
skipping any within SKIP_ARCSEC of one already taken. So a scheduled center
can lie outside its ellipse, and a selected source can have no center. Every
scheduled center is drawn in its ellipse (plots/) and listed in
catalog/selection.csv; the selection's own table of sources (RA and DEC in
degrees and optionally Vname) adds the sources left without one.
"""

import os
import csv
import argparse

import numpy as np

from . import layout, plots, schedule
from .classes import FOUND, better

DATA = os.path.join(os.path.dirname(__file__), 'data')
PACKAGED_FERMI = os.path.join(DATA, 'fermi_4fgl_dr3.fits')        # 4FGL-DR3, positions and ellipses only
PACKAGED_SELECTION = os.path.join(DATA, 'vlba_pcenters.fits')     # the 738 sources the selection chose

SIGMA_PER_95 = 2.4477           # sqrt(-2 ln 0.05): the 95% semi-axes in units of the position error

# The background: COUNT_NORM * S ** COUNT_SLOPE is the number of compact (milliarcsecond-scale)
# sources on the whole sky brighter than S Jy at 8 GHz (Schinzel et al. 2017, eq. 1; Petrov et
# al. 2013 give 327 and -1.237).
#
# FOR THE PAPER: these counts are an EXTRAPOLATION here. They were fitted between 0.18 and 5 Jy,
# where the VLBI catalog is complete, and our peaks are a few mJy, 10 to 70 times fainter. Petrov
# et al. 2013: "Assuming the parent population remains the same for sources as weak as 1 mJy, we
# can extrapolate". The paper has to state that assumption in its own words, or replace these
# counts with something measured at mJy level. Counts usually flatten toward faint fluxes; if
# these do, the true background is lower and the ratios below are too small.
# The flux used is the brighter of our two bands (4.3 or 7.6 GHz), not an 8 GHz flux.
COUNT_NORM = 374.0
COUNT_SLOPE = -1.2088
SKY_DEG2 = 41252.96             # the whole sky in square degrees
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


def background_density(peak_jy):
    """Compact sources brighter than ``peak_jy`` per square degree: the
    extrapolated counts, see COUNT_NORM"""
    return float(COUNT_NORM * peak_jy ** COUNT_SLOPE / SKY_DEG2)


def likelihood_ratio(n, peak_jy, major95_deg, minor95_deg):
    """(LR, chance sources expected inside the 95% ellipse) for a candidate
    of ``peak_jy`` found ``n`` position errors from the Fermi position"""
    expected = background_density(peak_jy) * np.pi * major95_deg * minor95_deg
    return float(np.exp(-n ** 2 / 2) / expected), float(expected)


def disk_ratio(n, peak_jy, sep_deg):
    """The ratio in the form of Petrov et al. 2013 and Schinzel et al. 2017:
    the chance sources are counted in the disk through the candidate, not in
    the 95% ellipse. Their threshold of 8 belongs to this form."""
    expected = background_density(peak_jy) * np.pi * sep_deg ** 2
    return float(np.exp(-n ** 2 / 2) / expected)


def associate(fields_csv, fermi_path):
    """One row per source with a detection or candidate (a field can hold
    two), with its nearest 4FGL source"""
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    fermi = Table.read(fermi_path, hdu=1)
    fermi_coords = SkyCoord(fermi['RAJ2000'], fermi['DEJ2000'])
    rows = []
    with open(fields_csv, newline='', encoding='utf-8') as f:
        for field in csv.DictReader(f):
            if field['class'] not in FOUND:
                continue
            center = SkyCoord(float(field['pc_ra']), float(field['pc_dec']), unit='deg')
            i = int(np.argmin(center.separation(fermi_coords).deg))
            major, minor, pos_angle = ellipse(fermi, i, 95)
            n = mahalanobis(center, fermi_coords[i], major / SIGMA_PER_95, minor / SIGMA_PER_95, pos_angle)
            sep = float(center.separation(fermi_coords[i]).deg)
            peaks = [float(field[k]) for k in ('lower_peak', 'upper_peak') if field[k]]
            snrs = [float(field[k]) for k in ('lower_peak_snr', 'upper_peak_snr') if field[k]]
            peak = max(peaks) if peaks else 0.0
            row = {'field': field['field'], 'source': int(field.get('source') or 1),
                   'candidate_id': field['candidate_id'],
                   'is_primary': field['is_primary'], 'class': field['class'],
                   'fermi': str(fermi['Source_Name'][i]).strip(), 'sep_arcmin': round(sep * 60, 3),
                   'n': round(n, 3), 'inside95': bool(n <= SIGMA_PER_95),
                   'peak_mjy': round(peak * 1e3, 3), 'snr': round(max(snrs), 1) if snrs else None,
                   'position_term': round(float(np.exp(-n ** 2 / 2)), 4),
                   'area95_arcmin2': round(np.pi * major * minor * 3600, 2),
                   'density_deg2': None, 'expected_chance': None, 'lr': None, 'lr_disk': None}
            if peak:
                lr, expected = likelihood_ratio(n, peak, major, minor)
                row['density_deg2'] = round(background_density(peak), 3)
                row['expected_chance'] = round(expected, 4)
                row['lr'] = round(lr, 3)
                row['lr_disk'] = round(disk_ratio(n, peak, sep), 3)
            rows.append(row)
    return rows


def ellipse(fermi, i, level):
    """[semi-major, semi-minor, position angle] in degrees of a 4FGL source
    at ``level`` (68 or 95), or None when the catalog has none"""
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
            name = schedule.normalize(row['field'])
            classes[name] = better(classes.get(name), row['class'])       # the better of a field's two sources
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


def run_session(session_dir, fermi_path, selected_path=None):
    """Score a session's detections against the Fermi catalog and account for
    its phase centers; the tables and sheets go into the session directory.
    Returns the scored rows."""
    fields_csv = os.path.join(session_dir, layout.CATALOG, 'catalog_fields.csv')
    rows = associate(fields_csv, fermi_path)
    out = os.path.join(session_dir, layout.CATALOG, 'associations.csv')
    columns = ['field', 'source', 'candidate_id', 'is_primary', 'class', 'fermi', 'sep_arcmin', 'n', 'inside95', 'peak_mjy',
               'snr', 'position_term', 'area95_arcmin2', 'density_deg2', 'expected_chance', 'lr', 'lr_disk']
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow(r)
            print(f"{r['field']:10} {r['source']} {r['class']:22} {r['fermi']:20} n={r['n']:5.2f} "
                  f"{'inside ' if r['inside95'] else 'outside'} peak={r['peak_mjy']:6.2f} mJy "
                  f"chance={r['expected_chance'] or 0:6.3f} LR={r['lr'] or 0:7.2f} disk form={r['lr_disk'] or 0:7.2f}")
    print(f'{len(rows)} candidates scored against the extrapolated compact-source counts '
          f'-> {os.path.relpath(out, session_dir)}')
    session = os.path.basename(os.path.normpath(session_dir))
    try:
        key_path = schedule.find_key(os.path.join(session_dir, layout.INPUT))
    except FileNotFoundError:
        print(f'no key file in {layout.INPUT}/: the phase centers are not accounted for')
        return rows
    panels = selection_panels(key_path, fields_csv, fermi_path, selected_path)
    listed = selection_rows(panels)
    out = os.path.join(session_dir, layout.CATALOG, 'selection.csv')
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=SELECTION_COLUMNS)
        w.writeheader()
        w.writerows(listed)
    centers = [r for r in listed if r['field']]
    missed = [r for r in listed if not r['field']]
    n_inside = sum(r['status'] == 'inside the ellipse' for r in centers)
    line = (f'{len(centers)} scheduled phase centers on {len(panels)} Fermi sources: {n_inside} inside their ellipse, '
            f'{len(centers) - n_inside} outside; {sum(r["on_disk"] for r in centers)} in the data')
    if selected_path:
        line += f'; {len(missed)} selected sources have no phase center'
    print(f'{line} -> {os.path.relpath(out, session_dir)}')
    sheet = os.path.join(session_dir, layout.plot('fermi', 'association'))
    os.makedirs(os.path.dirname(sheet), exist_ok=True)
    made = plots.fermi_sheet(panels, sheet, CIRCLE_ARCMIN, with_selected=bool(selected_path),
                             title=f'{session}: scheduled phase centers and the Fermi ellipses they were selected in')
    if made:
        print(f'[plots] {os.path.relpath(made, session_dir)}')
    sheet = os.path.join(session_dir, layout.plot('associations', 'association'))
    made = plots.association_sheet(rows, panels, sheet, SIGMA_PER_95,
                                   title=f'{session}: the likelihood ratio of each detection, term by term')
    if made:
        print(f'[plots] {os.path.relpath(made, session_dir)}')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('session_dir')
    parser.add_argument('--fermi', default=PACKAGED_FERMI, help='Fermi catalog FITS (default: the packaged 4FGL-DR3)')
    parser.add_argument('--selected', default=PACKAGED_SELECTION,
                        help='FITS table of the sources the selection chose (default: the packaged one)')
    args = parser.parse_args(argv)
    return run_session(args.session_dir, args.fermi, args.selected)


if __name__ == '__main__':
    main()
