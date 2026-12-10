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
S is the candidate's flux at our upper band, measured or scaled from the
lower band (see ASSUMED_ALPHA).
The same ratio in the form of that paper, which counts the chance sources in
the disk through the candidate, is written beside it as ``lr_disk``. No
threshold is set on either.

The ``association`` step runs this at the end of the pipeline against the
packaged tables (``config.fermi_catalog`` names another Fermi catalog). By
hand, to try a catalog without touching the config:

    python -m brightpipe.association <session_dir> [--fermi <catalog.fits>] [--selected <table.fits>]

Reads catalog/catalog_fields.ecsv, writes catalog/associations.ecsv and prints
it; with a key file in input/ it also draws plots/ ``associations``, a panel
per scored field with the terms of its ratio.

It also accounts for the phase centers. The sample was selected as the VLASS
sources inside a Fermi 95% ellipse, but the key files were built by another
rule: one pointing per bright VLASS source, a phase center on every VLASS
source within CIRCLE_ARCMIN of the pointing, taken faint to bright and
skipping any within SKIP_ARCSEC of one already taken. So a scheduled center
can lie outside its ellipse, and a selected source can have no center. Every
scheduled center is drawn in its ellipse (plots/) and listed in
catalog/selection.ecsv; the selection's own table of sources (RA and DEC in
degrees and optionally Vname) adds the sources left without one.
"""

import os
import argparse

import numpy as np

from . import layout, plots, schedule, tables
from .classes import FOUND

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
COUNT_NORM = 374.0
COUNT_SLOPE = -1.2088

# The flux that goes into the counts (Seth, 2026-12-09). The counts are at 8 GHz, so the flux is
# taken at our upper band (7.6 GHz; the 2% from there to 8 GHz is not applied). Three cases, and
# ``flux_from`` in associations.ecsv says which one a source used:
#   'upper'         the upper band has a flux of the source: that flux
#   'lower scaled'  only the lower band has one: it is scaled to the upper band's frequency with
#                   the spectral index ASSUMED_ALPHA
#   'upper limit'   as above, but the upper band was imaged and its 6 sigma limit is lower than
#                   the scaled flux (the source is steeper than assumed): the limit
# Every flux is the one in catalog_fields.ecsv, primary beam taken out. The ratio is not sensitive
# to the index: half a unit either way moves the scaled flux by a factor 1.32 and the ratio by
# 1.40. The papers the counts come from had a flux measured near 8 GHz for every source and
# scaled nothing (Schinzel et al. 2017, Petrov et al. 2013).
#
# FOR THE PAPER, ready to lift: "The background term needs a flux density at the frequency of
# the counts, 8 GHz. Where a source is detected at 7.6 GHz we use that flux density. Where it is
# detected at 4.4 GHz only, we scale the 4.4 GHz flux density to 7.6 GHz with an assumed spectral
# index of -0.5, and use the 7.6 GHz upper limit instead when that is lower."
ASSUMED_ALPHA = -0.5
SKY_DEG2 = 41252.96             # the whole sky in square degrees
CIRCLE_ARCMIN = 5.04    # the key-file builder gave every VLASS source this close to a pointing a phase center
SKIP_ARCSEC = 15.0      # and skipped a source this close to one that already had a center
SAME_ARCSEC = 2.0       # a selected source and a phase center this close are the same source
# The two tables the association writes into catalog/, each column as (name, type, unit, what it holds)

# associations.ecsv: a row per field with a detection or candidate, scored against its nearest Fermi source
ASSOCIATION_TABLE = [
    ('field', str, None, 'phase center'),
    ('candidate_id', str, None, 'as in catalog_fields.ecsv'),
    ('is_primary', bool, None, 'as in catalog_fields.ecsv'),
    ('class', str, None, 'detection class of the field'),
    ('fermi', str, None, 'the nearest source of the Fermi catalog'),
    ('sep_arcmin', float, 'arcmin', 'distance of the phase center from the Fermi position'),
    ('n', float, None, 'that distance in 1 sigma position errors of the Fermi source (its 95% ellipse over 2.4477)'),
    ('inside95', bool, None, 'the phase center lies inside the 95% ellipse'),
    ('flux_mjy', float, 'mJy', 'the flux put into the source counts, at the upper subband'),
    ('flux_from', str, None, "where that flux came from: 'upper', 'lower scaled' (the lower subband carried over with "
                             "association.ASSUMED_ALPHA) or 'upper limit'"),
    ('snr', float, None, 'the higher of the SNRs of the two subbands'),
    ('position_term', float, None, 'exp(-n^2 / 2)'),
    ('area95_arcmin2', float, 'arcmin2', 'area of the 95% ellipse'),
    ('density_deg2', float, 'deg-2', 'compact sources brighter than flux_mjy per square degree, from the all-sky counts'),
    ('expected_chance', float, None, 'such sources expected inside the 95% ellipse by chance'),
    ('lr', float, None, 'likelihood ratio: position_term over expected_chance'),
    ('lr_disk', float, None, 'the same with the chance sources counted in the disk through the source, as in the papers'),
]
# selection.ecsv: a row per scheduled phase center, then a row per selected source that has none
SELECTION_TABLE = [
    ('fermi', str, None, 'Fermi source the pointing was aimed at'),
    ('pointing', str, None, 'pointing center'),
    ('field', str, None, 'phase center; blank for a selected source that has none'),
    ('vlass', str, None, 'VLASS source'),
    ('ra', float, 'deg', 'right ascension'),
    ('dec', float, 'deg', 'declination'),
    ('status', str, None, 'inside or outside the 95% ellipse, or why a selected source has no phase center'),
    ('ellipse_dist', float, None, 'distance from the Fermi position in units of its 95% ellipse; under 1 is inside'),
    ('off_axis_arcmin', float, 'arcmin', 'offset from the pointing center'),
    ('on_disk', bool, None, 'the phase center is in the data of the session'),
    ('class', str, None, 'detection class of the field'),
]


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


def number(value):
    """A table value as a float; None where the table is blank"""
    if value is None or value == '':
        return None
    return float(value)


def ratio_flux(field):
    """(flux in Jy at the upper band, which case of ASSUMED_ALPHA gave it)
    for a row of catalog_fields.ecsv; (None, '') when it has no flux to use"""
    lower, upper = number(field['lower_flux']), number(field['upper_flux'])
    upper_is_limit = bool(field['upper_is_limit'])
    if upper is not None and not upper_is_limit:
        return upper, 'upper'
    lower_freq, upper_freq = number(field['lower_freq_hz']), number(field['upper_freq_hz'])
    lower_is_limit = bool(field['lower_is_limit'])
    if lower is None or lower_is_limit or not lower_freq or not upper_freq:
        return None, ''
    scaled = lower * (upper_freq / lower_freq) ** ASSUMED_ALPHA
    if upper is not None and upper < scaled:
        return upper, 'upper limit'
    return scaled, 'lower scaled'


def associate(fields_csv, fermi_path):
    """One row per field with a detection or candidate, with its nearest
    4FGL source"""
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    fermi = Table.read(fermi_path, hdu=1)
    fermi_coords = SkyCoord(fermi['RAJ2000'], fermi['DEJ2000'])
    rows = []
    for field in tables.read(fields_csv):
        if field['class'] not in FOUND:
            continue
        center = SkyCoord(float(field['pc_ra']), float(field['pc_dec']), unit='deg')
        i = int(np.argmin(center.separation(fermi_coords).deg))
        major, minor, pos_angle = ellipse(fermi, i, 95)
        n = mahalanobis(center, fermi_coords[i], major / SIGMA_PER_95, minor / SIGMA_PER_95, pos_angle)
        sep = float(center.separation(fermi_coords[i]).deg)
        snrs = []
        for band in ('lower', 'upper'):
            snr = number(field[f'{band}_snr'])
            if snr is None:               # a band that does not count has only its dirty-image number
                snr = number(field[f'{band}_detect_snr'])
            if snr is not None:
                snrs.append(snr)
        flux, flux_from = ratio_flux(field)
        row = {'field': field['field'], 'candidate_id': field['candidate_id'],
               'is_primary': field['is_primary'], 'class': field['class'],
               'fermi': str(fermi['Source_Name'][i]).strip(), 'sep_arcmin': round(sep * 60, 3),
               'n': round(n, 3), 'inside95': bool(n <= SIGMA_PER_95),
               'flux_mjy': None, 'flux_from': flux_from, 'snr': round(max(snrs), 1) if snrs else None,
               'position_term': round(float(np.exp(-n ** 2 / 2)), 4),
               'area95_arcmin2': round(np.pi * major * minor * 3600, 2),
               'density_deg2': None, 'expected_chance': None, 'lr': None, 'lr_disk': None}
        if flux:
            lr, expected = likelihood_ratio(n, flux, major, minor)
            row['flux_mjy'] = round(flux * 1e3, 3)
            row['density_deg2'] = round(background_density(flux), 3)
            row['expected_chance'] = round(expected, 4)
            row['lr'] = round(lr, 3)
            row['lr_disk'] = round(disk_ratio(n, flux, sep), 3)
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
    for row in tables.read(fields_csv):
        name = schedule.normalize(row['field'])
        classes[name] = row['class']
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


def run_session(session_dir, fermi_path, selected_path=None, session=None):
    """Score a session's detections against the Fermi catalog and account for
    its phase centers; the tables and sheets go into the session directory.
    ``session`` names it in the titles (default: the directory name).
    Returns the scored rows."""
    fields_csv = os.path.join(session_dir, layout.CATALOG, 'catalog_fields.ecsv')
    rows = associate(fields_csv, fermi_path)
    out = os.path.join(session_dir, layout.CATALOG, 'associations.ecsv')
    tables.write(out, ASSOCIATION_TABLE, rows)
    for r in rows:
        print(f"{r['field']:10} {r['class']:22} {r['fermi']:20} n={r['n']:5.2f} "
              f"{'inside ' if r['inside95'] else 'outside'} flux={r['flux_mjy'] or 0:6.2f} mJy {r['flux_from']:12} "
              f"chance={r['expected_chance'] or 0:6.3f} LR={r['lr'] or 0:7.2f} disk form={r['lr_disk'] or 0:7.2f}")
    print(f'{len(rows)} candidates scored against the extrapolated compact-source counts '
          f'-> {os.path.relpath(out, session_dir)}')
    session = session or os.path.basename(os.path.normpath(session_dir))
    try:
        key_path = schedule.find_key(os.path.join(session_dir, layout.INPUT))
    except FileNotFoundError:
        print(f'no key file in {layout.INPUT}/: the phase centers are not accounted for')
        return rows
    panels = selection_panels(key_path, fields_csv, fermi_path, selected_path)
    listed = selection_rows(panels)
    out = os.path.join(session_dir, layout.CATALOG, 'selection.ecsv')
    tables.write(out, SELECTION_TABLE, listed)
    for name in ('associations.csv', 'selection.csv'):       # the same tables as written before 2026-12-10
        old = os.path.join(session_dir, layout.CATALOG, name)
        if os.path.exists(old):
            os.remove(old)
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
