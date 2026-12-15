import os, sys, json, types, tempfile, importlib

PKG_ROOT = sys.argv[1]
sys.path.insert(0, PKG_ROOT)

# Stub the CASA-only deps so step modules import without CASA
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)

from brightpipe.config import Config
from brightpipe.context import PipelineContext, CalTable
from brightpipe.config import ALL_STEPS
import math
import io
import contextlib
from brightpipe.steps import catalog as _cat
from brightpipe import catalog_columns as _columns

def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)

# --- association from catalog_fields.ecsv against a synthetic 4FGL table (CASA-free)
from brightpipe import association as _assoc
from astropy.table import Table as _Table
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435C')
    os.makedirs(os.path.join(run, 'catalog'))
    def _scored_field(name, kind, ra, lower=('', ''), upper=('', ''), snr=''):
        return {'field': name, 'candidate_id': 'C001', 'is_primary': True, 'class': kind, 'pc_ra': ra, 'pc_dec': 10.7,
                'lower_freq_hz': 4.0e9, 'upper_freq_hz': 8.0e9, 'lower_flux': lower[0], 'lower_flux_err': lower[1],
                'lower_is_limit': False if lower[0] else None,
                'upper_flux': upper[0], 'upper_flux_err': '' if upper[1] == 'limit' else upper[1],
                'upper_is_limit': (upper[1] == 'limit') if upper[0] else None, 'lower_snr': snr, 'upper_snr': '',
                'lower_detect_snr': 30.0, 'upper_detect_snr': ''}
    rows = [_scored_field('P173P00', _cat.SINGLE, 205.5, lower=(3e-3, 1e-4), snr=31.0),
            _scored_field('P173P01', 'none', 205.6)]
    half = 2.0 ** _assoc.ASSUMED_ALPHA       # the lower flux carried over the octave of this table
    check(_assoc.ratio_flux(rows[0]) == (3e-3 * half, 'lower scaled')
          and _assoc.ratio_flux(_scored_field('X', _cat.DUAL, 1.0, lower=(3e-3, 1e-4), upper=(1e-3, 2e-4))) == (1e-3, 'upper')
          and _assoc.ratio_flux(_scored_field('X', _cat.SINGLE, 1.0, lower=(3e-3, 1e-4), upper=(1.2e-3, 'limit'))) == (1.2e-3, 'upper limit')
          and _assoc.ratio_flux(_scored_field('X', _cat.SINGLE, 1.0, lower=(3e-3, 1e-4), upper=(9e-3, 'limit'))) == (3e-3 * half, 'lower scaled')
          and _assoc.ratio_flux(_scored_field('X', _cat.SINGLE, 1.0, upper=(2e-3, 1e-4))) == (2e-3, 'upper')
          and _assoc.ratio_flux(_scored_field('X', 'none', 1.0)) == (None, ''),
          'the flux of the ratio: the upper band where it has one, else the lower band scaled, no more than the upper limit')
    from brightpipe import tables as _tables
    fields_path = os.path.join(run, 'catalog', 'catalog_fields.ecsv')
    _tables.write(fields_path, _columns.FIELD_TABLE, rows)
    back = _tables.read(fields_path)
    check(list(back[0]) == _cat.FIELD_COLUMNS and back[0]['lower_flux'] == 3e-3 and back[0]['upper_flux'] is None
          and back[0]['is_primary'] is True and back[1]['note'] == '' and back[1]['lower_snr'] is None,
          'a table goes to ECSV and back: every column of its description, numbers as numbers, '
          'a blank as None among numbers and as an empty text among text')
    header = open(fields_path).read().split('session,field')[0]
    check('name: lower_flux, unit: Jy' in header and 'name: lower_peak, unit: Jy / beam' in header
          and 'robust rms of the dirty image' in header,
          'the header of a table carries the unit of each column and the line on what it holds')
    t = _Table({'Source_Name': ['4FGL J1342.0+1043'], 'RAJ2000': [205.52], 'DEJ2000': [10.72],
                'Conf_68_SemiMajor': [0.05], 'Conf_68_SemiMinor': [0.04], 'Conf_68_PosAng': [30.0],
                'Conf_95_SemiMajor': [0.08], 'Conf_95_SemiMinor': [0.065], 'Conf_95_PosAng': [30.0]})
    t['RAJ2000'].unit = 'deg'; t['DEJ2000'].unit = 'deg'
    fermi = os.path.join(tmp, 'fermi.fits'); t.write(fermi)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        out = _assoc.run_session(run, fermi)
    # the counts are all-sky: about 100,000 compact sources above 10 mJy (Schinzel et al. 2017)
    check(abs(_assoc.background_density(0.01) * _assoc.SKY_DEG2 - 97830) < 5,
          'the background is the all-sky count of compact sources brighter than the candidate')
    lr_check, chance_check = _assoc.likelihood_ratio(0.0, 0.01, 0.08, 0.065)
    check(abs(chance_check - _assoc.background_density(0.01) * math.pi * 0.08 * 0.065) < 1e-9
          and abs(lr_check * chance_check - 1.0) < 1e-9
          and abs(_assoc.likelihood_ratio(2.0, 0.01, 0.08, 0.065)[0] / lr_check - math.exp(-2.0)) < 1e-9,
          'the likelihood ratio is exp(-n^2/2) over the chance sources expected in the 95% ellipse')
    # the papers' form: exp(-n^2/2) / (N(>S) d^2 / 4), d in radians
    d_check = math.radians(0.05)
    check(abs(_assoc.disk_ratio(1.0, 0.01, 0.05) - math.exp(-0.5) / (374 * 0.01 ** -1.2088 * d_check ** 2 / 4))
          < 1e-6 * _assoc.disk_ratio(1.0, 0.01, 0.05),
          'the disk form is the ratio of Petrov et al. 2013 and Schinzel et al. 2017')
    check(len(out) == 1 and out[0]['field'] == 'P173P00' and out[0]['inside95']
          and out[0]['flux_from'] == 'lower scaled' and abs(out[0]['flux_mjy'] - 3.0 * half) < 1e-3 and out[0]['snr'] == 31.0
          and abs(out[0]['lr'] - out[0]['position_term'] / out[0]['expected_chance']) < 0.02 * out[0]['lr'],
          'association scores only fields with a detection or candidate, by offset in position errors')
    check(os.path.exists(os.path.join(run, 'catalog', 'associations.ecsv')), 'associations.ecsv written')
    check('no key file' in said.getvalue() and not os.path.exists(os.path.join(run, 'plots', '12_fermi.png')),
          'without a key file the associations are still written and the phase centers are left unaccounted')

    # the phase centers against the ellipse: P173p00 on the pointing and in the data, p01 inside but in a
    # file that is not there, p02 a source 4 arcmin off and outside the ellipse
    os.makedirs(os.path.join(run, 'input'))
    with open(os.path.join(run, 'input', 'bb435c_mpc.key'), 'w') as f:
        f.write("expcode  = 'BB435C'\n"
                "srccat /\n"
                "source='1339+109'  RA=13:42:00.0000  DEC=+10:42:00.000  EQUINOX='J2000' // TAG\n"
                "source='P173p00'   RA=13:42:00.0000  DEC=+10:42:00.000  EQUINOX='J2000' // V1Q J134200.00+104200.0\n"
                "source='P173p01'   RA=13:42:06.0000  DEC=+10:43:30.000  EQUINOX='J2000' // V1Q J134206.00+104330.0\n"
                "source='P173p02'   RA=13:42:00.0000  DEC=+10:38:00.000  EQUINOX='J2000' // V1Q J134200.00+103800.0\n"
                "source='0000+000'  RA=00:00:00.0000  DEC=+00:00:00.000  EQUINOX='J2000' // CAL\n"
                "endcat /\n"
                "pcenters /\nname='1339+109_pcn' sources='P173p00','P173p01','P173p02' /\nendcent /\n"
                "  source= 0000+000  dwell=   30.0  centers='' / ! scan 1 num_sta 8 object: primary target phase calibrator prior\n"
                "  source= 1339+109  dwell=  210.0  centers='1339+109_pcn' / ! scan 2 num_sta 8 object: primary target\n")
    # the selection's own sources: the three with a center's position or near one, and two without a center
    chosen = _Table({'Vname': ['on P00', 'beside P01', 'far', 'outside'],
                     'RA': [205.5, 205.525 + 8.0 / 3600, 205.5556, 206.0],
                     'DEC': [10.7, 10.725, 10.7806, 10.7]})
    chosen_path = os.path.join(tmp, 'chosen.fits'); chosen.write(chosen_path)
    key_path = os.path.join(run, 'input', 'bb435c_mpc.key')
    fields_csv = os.path.join(run, 'catalog', 'catalog_fields.ecsv')
    panels = _assoc.selection_panels(key_path, fields_csv, fermi, chosen_path)
    centers = {c['name']: c for c in panels[0]['centers']}
    check(len(panels) == 1 and panels[0]['pointings'][0][0] == '1339+109' and len(centers) == 3
          and panels[0]['conf95'] == [0.08, 0.065, 30.0],
          'selection_panels puts every scheduled phase center under the Fermi source nearest its pointing')
    check(centers['P173P00']['inside'] and centers['P173P00']['on_disk'] and centers['P173P00']['class'] == _cat.SINGLE
          and centers['P173P01']['inside'] and centers['P173P01']['on_disk'] and centers['P173P01']['class'] == 'none'
          and not centers['P173P02']['inside'] and not centers['P173P02']['on_disk'] and centers['P173P02']['ellipse_dist'] > 1,
          'a center is inside or outside the 95% ellipse, and in the data when the field catalog has it')
    missed = {m['vlass']: m for m in panels[0]['missed']}
    check(sorted(missed) == ['beside P01', 'far'] and missed['beside P01']['beside'] == 'P173P01'
          and missed['far']['beside'] == '' and missed['far']['off_axis_arcmin'] > _assoc.CIRCLE_ARCMIN,
          'a selected source inside the ellipse with no center is listed: beside a center that took its place, or beyond the circle')
    listed = _assoc.selection_rows(panels)
    status = [r['status'] for r in listed]
    check(status == ['inside the ellipse', 'inside the ellipse', 'outside the ellipse',
                     'no phase center: beside P173P01', 'no phase center: beyond the circle'],
          'selection_rows lists the scheduled centers and then the selected sources without one')
    with contextlib.redirect_stdout(io.StringIO()) as said:
        _assoc.main([run, '--fermi', fermi, '--selected', chosen_path])
    check('3 scheduled phase centers on 1 Fermi sources: 2 inside their ellipse, 1 outside; 2 in the data; '
          '2 selected sources have no phase center' in said.getvalue(),
          'the association run says how the phase centers stand')
    check(os.path.exists(os.path.join(run, 'plots', '12_fermi.png'))
          and os.path.exists(os.path.join(run, 'plots', '12_associations.png'))
          and os.path.exists(os.path.join(run, 'catalog', 'selection.ecsv')),
          'the Fermi sheet, the association sheet and selection.ecsv are written with the associations')
    # the step: the config's catalog, recorded by name and digest
    from brightpipe.steps import association as _assoc_step
    from brightpipe.config import Config as _StepConfig
    class _StepCtx:
        pass
    fake = _StepCtx()
    fake.workdir = run
    fake.session_name = 'BB435X'
    fake.field_subset = None
    fake.config = _StepConfig(fermi_catalog=fermi)
    with contextlib.redirect_stdout(io.StringIO()):
        _assoc_step.run(fake)
    check(fake.association['fermi'] == 'fermi.fits' and len(fake.association['sha256']) == 64
          and fake.association['scored'] == 1 and fake.association['inside95'] == 1,
          'the association step uses config.fermi_catalog and records it by name and digest')
    check(len(_Table.read(_assoc.PACKAGED_FERMI, hdu=1)) == 6659 and len(_Table.read(_assoc.PACKAGED_SELECTION)) == 738
          and ALL_STEPS[-1] == 'association',
          'the packaged Fermi and selection tables are there, and the association is the last step')
    no_panel = _assoc.selection_panels(key_path, fields_csv, fermi)
    check(no_panel[0]['missed'] == [], 'without the selection table nothing is called missed')
    from brightpipe.plots import sky as _sky
    line, labels = _sky.panel_names(panels[0])
    check(line == 'pointing P173 (1339+109)' and labels == {'P173P00': '00', 'P173P01': '01', 'P173P02': '02'},
          'a panel with one pointing number puts it in the title and labels its centers by number')
    two = {'pointings': [('A', 0, 0), ('B', 0, 0)],
           'centers': [{'name': 'P001P00', 'pointing': 'A'}, {'name': 'P002P00', 'pointing': 'B'}]}
    line, labels = _sky.panel_names(two)
    check(line == 'pointings P001 (A), P002 (B)' and labels == {'P001P00': 'P001P00', 'P002P00': 'P002P00'},
          'a panel with two pointing numbers keeps the full center names')
