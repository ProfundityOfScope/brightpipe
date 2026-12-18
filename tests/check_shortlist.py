import os, sys, json, types, tempfile, importlib

PKG_ROOT = sys.argv[1]
sys.path.insert(0, PKG_ROOT)

# Stub the CASA-only deps so step modules import without CASA
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)

from brightpipe.config import Config
from brightpipe.context import PipelineContext, CalTable
from brightpipe.plots import sky as _sky
from brightpipe.steps import catalog as _cat
from astropy.table import Table as _Table
from brightpipe import tables as _tables

def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)

# --- the shortlist over sessions: repeats, the cutoff, panels joined (CASA-free)
from brightpipe import shortlist as _short
def _scored(session, field, fermi, snr, lr, ra=None):
    places = {'P001P00': 10.0, 'P001P01': 10.01, 'P002P00': 20.0, 'P003P00': 30.0}
    return {'session': session, 'field': field, 'fermi': fermi, 'snr': snr, 'lr': lr,
            'pc_ra': places[field] if ra is None else ra, 'pc_dec': 1.0}
rows = [_scored('A', 'P001P00', 'F1', 9.0, 5.0), _scored('B', 'P001P00', 'F1', 12.0, 6.0),
        _scored('A', 'P001P01', 'F1', 7.0, 0.5), _scored('A', 'P002P00', 'F2', 8.0, 2.0),
        _scored('B', 'P003P00', 'F3', 6.5, None)]
_short.mark_repeats(rows)
check([r['repeat_of'] for r in rows] == ['B P001P00', '', '', '', ''],
      'a field in two sessions counts once, from the session with the higher SNR')
same = [_scored('A', 'P002P00', 'F2', 8.0, 2.0), _scored('A', '1727-29A', 'F2', 8.5, 2.1, ra=20.0 + 0.5 / 3600),
        _scored('A', 'P003P00', 'F3', 7.0, 1.0)]
_short.mark_repeats(same)
check([r['repeat_of'] for r in same] == ['A 1727-29A', '', ''],
      'two field names on one position in one session are one place: the stronger keeps its row')
groups = _short.apply_cutoff(rows, 2.0)
check([r['passes'] for r in rows] == [False, True, False, True, False]
      and [r['rank_in_fermi'] for r in rows] == [None, 1, 2, 1, None] and sorted(groups) == ['F1', 'F2'],
      'a source passes at the cutoff or above; a repeat and an unscored source do not, and neither is ranked')
check([(r['fermi'], r['session'], r['field']) for r in sorted(rows, key=_short.fermi_order)]
      == [('F1', 'B', 'P001P00'), ('F1', 'A', 'P001P01'), ('F1', 'A', 'P001P00'), ('F2', 'A', 'P002P00'), ('F3', 'B', 'P003P00')],
      'the tables run by Fermi source name; within one, its ranked sources by rank and then the repeats')
sl_columns = _short.table_columns()
check(_tables.names(sl_columns) == _short.COLUMNS and all(len(c) == 4 and c[3] for c in sl_columns),
      'every column of the shortlist tables has a description, taken from the session tables or its own')
with tempfile.TemporaryDirectory() as tmp:
    rows[1].update({'lower_flux': 3e-3, 'lower_flux_err': 1e-4, 'lower_is_limit': False,
                    'upper_flux': 1.2e-3, 'upper_is_limit': True, 'note': 'upper: 6 sigma limit, nothing counted'})
    sl_cards = _short.header_cards(['A', 'B'], 2.0, os.path.join(tmp, 'fermi.fits'))
    sl_every = os.path.join(tmp, 'associations_all.fits')
    sl_short = os.path.join(tmp, 'shortlist.fits')
    _tables.write_fits(sl_every, sl_columns, rows, sl_cards)
    _tables.write_fits(sl_short, sl_columns, [r for r in rows if r['passes']], sl_cards)
    _tables.write_fits(os.path.join(tmp, 'empty.fits'), sl_columns, [], sl_cards)
    sl_back = _Table.read(sl_every)
    sl_passed = _Table.read(sl_short)
    check(sl_back.colnames == _short.COLUMNS and sl_passed.colnames == sl_back.colnames and len(sl_back) == 5
          and [str(f) for f in sl_passed['field']] == [str(f) for f in sl_back['field'][sl_back['passes']]]
          and len(_Table.read(os.path.join(tmp, 'empty.fits'))) == 0,
          'the shortlist is the rows of associations_all that pass, under the same columns; one with no rows still writes')
    check(str(sl_back['lower_flux'].unit) == 'Jy' and str(sl_back['sep_arcmin'].unit) == 'arcmin'
          and sl_back['lr'].description.startswith('likelihood ratio') and sl_back['passes'].description
          and sl_back.meta['SESSIONS'] == 'A B' and sl_back.meta['LRCUTOFF'] == 2.0 and sl_back.meta['FERMI'] == 'fermi.fits'
          and sl_back.meta['RADESYS'] == 'ICRS' and sl_back.meta['CREATOR'].startswith('brightpipe ')
          and tmp not in repr(sl_back.meta),
          'the FITS tables carry units, descriptions, and a header that names the code, the sessions, the cutoff '
          'and the Fermi catalog by its name alone')
    check(bool(sl_back['lr'].mask[4]) and bool(sl_back['rank_in_fermi'].mask[4]) and int(sl_back['rank_in_fermi'][1]) == 1
          and float(sl_back['upper_flux'][1]) == 1.2e-3 and bool(sl_back['upper_is_limit'][1])
          and bool(sl_back['upper_flux_err'].mask[1]) and not bool(sl_back['lower_is_limit'][1])
          and not bool(sl_back['upper_is_limit'][0]) and bool(sl_back['upper_flux'].mask[0])
          and str(sl_back['repeat_of'][0]) == 'B P001P00' and bool(sl_back['repeat_of'].mask[1]),
          'in FITS a blank number or text reads back blank, and a flag with no flux beside it reads false')
def _center(name, on_disk, kind):
    return {'name': name, 'on_disk': on_disk, 'class': kind}
def _missed(ra):
    return {'ra': ra, 'dec': 1.0, 'beside': ''}
first = {'name': 'F1', 'ra': 10.0, 'dec': 1.0, 'conf95': None, 'pointings': [('X', 10.0, 1.0)],
         'centers': [_center('P001P00', True, 'none'), _center('P001P01', False, '')], 'missed': [_missed(10.1), _missed(10.2)]}
second = {'name': 'F1', 'ra': 10.0, 'dec': 1.0, 'conf95': None, 'pointings': [('X', 10.0, 1.0), ('Y', 10.1, 1.0)],
          'centers': [_center('P001P00', True, _cat.DUAL), _center('P001P01', True, 'none'), _center('P001P02', True, 'none')],
          'missed': [_missed(10.2)]}
joined = _short.merge_panels([{'panels': [first]}, {'panels': [second]}])['F1']
check([p[0] for p in joined['pointings']] == ['X', 'Y']
      and [(c['name'], c['class']) for c in joined['centers']] == [('P001P00', _cat.DUAL), ('P001P01', 'none'), ('P001P02', 'none')]
      and [m['ra'] for m in joined['missed']] == [10.2] and len(first['centers']) == 2,
      'panels of one Fermi source join: a center is drawn as the session that did better has it, and a selected '
      'source is missed only where every session missed it')
with tempfile.TemporaryDirectory() as tmp:
    for name, files in (('BB435B', ['state.json', 'catalog/catalog_fields.ecsv']), ('BB435A', ['state.json']),
                        ('BB435C', ['state.json', 'catalog/catalog_fields.ecsv']), ('notes', ['readme.txt'])):
        for rel in files:
            os.makedirs(os.path.dirname(os.path.join(tmp, name, rel)), exist_ok=True)
            open(os.path.join(tmp, name, rel), 'w').close()
    json.dump({'status': {'catalog': True}}, open(os.path.join(tmp, 'BB435B', 'state.json'), 'w'))
    json.dump({'status': {'imaging': True}}, open(os.path.join(tmp, 'BB435C', 'state.json'), 'w'))
    ready, waiting = _short.find_sessions(tmp)
    check(ready == [os.path.join(tmp, 'BB435B')] and waiting == ['BB435A', 'BB435C'],
          'the shortlist reads the session folders whose catalog step is complete and names the others, '
          'one left half-rerun with an old catalog on disk among them')
    check(_short.session_lines([('BB435B', 'read'), ('BB435O', 'read')], waiting)
          == ['BB435A: ' + _short.LEFT_OUT, 'BB435B: read', 'BB435C: ' + _short.LEFT_OUT, 'BB435O: read'],
          'the sessions get a line each in one list by name, the ones left out in their place')
    os.chdir(os.path.join(tmp, 'notes'))
    try:
        _short.main(['--lr', '2'])
        stopped = ''
    except SystemExit as e:
        stopped = str(e)
    os.chdir(os.path.abspath(PKG_ROOT))
    check(stopped.startswith("not running where I'd expect to"),
          'run in a folder without session folders, the shortlist says so and stops')
from brightpipe.plots import shortlist as _pages
def _mark(kind, inside=True, on_disk=True, **more):
    return _sky.center_style({'inside': inside, 'on_disk': on_disk, 'class': kind}, **more)
full, half = _mark(_cat.DUAL), _mark(_cat.SINGLE)
check(full['mfc'] == _sky.INSIDE and 'fillstyle' not in full and half['fillstyle'] == 'left'
      and half['markerfacecoloralt'] == 'white' and full['ms'] == half['ms'] == _sky.FOUND_PT,
      'a found source carries its class in the fill of its marker: full or half')
check(_mark(_cat.DUAL, inside=False)['marker'] == 's' and _mark(_cat.DUAL, inside=False)['mfc'] == _sky.OUTSIDE,
      'on a session\'s sheets the color says where a source lies: blue inside its ellipse, orange outside')
check(_mark('none')['ms'] == _sky.QUIET_PT and _mark('none')['mfc'] == _sky.INSIDE and _mark('no data')['mfc'] == 'white'
      and _mark('none', on_disk=False)['mfc'] == 'white' and _mark(_cat.DUAL, size=_sky.CROWD_PT)['ms'] == _sky.CROWD_PT
      and _sky.center_style({'inside': True, 'on_disk': True, 'class': 'none'}, _cat.SINGLE)['fillstyle'] == 'left',
      'a center with nothing found is small, white when it has no image; a source takes its own class over its center\'s')
check(_pages.sexagesimal(262.7464689276747, -11.365943677777777) == ('17:30:59.1525', '-11:21:57.397')
      and _pages.sexagesimal(14.99999999, 0.0) == ('01:00:00.0000', '+00:00:00.000'),
      'sexagesimal writes a position in hours and degrees and carries a rounded 60 seconds over')
_limit = {'upper_flux': 0.0032, 'upper_flux_err': None, 'upper_is_limit': True, 'upper_snr': 4.1}
_none = {'lower_flux': None, 'lower_flux_err': None, 'lower_is_limit': None, 'lower_snr': None}
_value = {'lower_flux': 0.002, 'lower_flux_err': 0.0003, 'lower_is_limit': False, 'lower_snr': 36.4}
check(_pages.band_text(_limit, 'upper') == 'under 3.20 mJy  (4.1σ)' and _pages.band_text(_none, 'lower') == 'no flux'
      and _pages.band_text(_value, 'lower') == '2.00 ± 0.30 mJy  (36σ)'
      and _pages.index_text({'alpha': '-0.38', 'alpha_err': '', 'alpha_note': '<'}) == 'at most \u22120.38',
      'the shortlist pages write a limit as a limit, and the sigma of a band\'s fit in parentheses')
long_note = 'upper: 3 usable antennas, 4 needed; a part of the note that runs on well past the width of its square'
check(_pages.note_line('short') == 'short' and len(_pages.note_line(long_note)) <= _pages.NOTE_CHARS
      and _pages.note_line(long_note).endswith(' ...'),
      'a note on a shortlist page keeps to one line of its square')
check(_pages.mark_style(_cat.DUAL, True)['mfc'] == _pages.SHORTLISTED and _pages.mark_style(_cat.DUAL, False)['mfc'] == _pages.OTHER
      and _pages.mark_style(_cat.SINGLE, True)['fillstyle'] == 'left' and _pages.mark_style(_cat.DUAL, True)['marker'] == 'o',
      'on the shortlist pages a source that passes is blue and any other gray, and the fill is its class')
_two = [{'code': 'A', 'fermi': 30, 'fields': 61, 'found': 29, 'passing': 19},
        {'code': 'O', 'fermi': 12, 'fields': 20, 'found': 7, 'passing': 4}]
check(_pages.session_lines(_two)[-1] == ['total', 42, 81, 36, 23] and len(_pages.session_lines(_two)) == 3
      and _pages.session_lines(_two, 40)[-1][1] == 40,
      'the sessions\' table ends in their total, a Fermi source of two sessions counted once')
check(_pages.list_room(_two) >= _pages.LIST_LEAST and _pages.list_room(_two * 8) == 0,
      'the list starts under the overview\'s panel only when LIST_LEAST lines fit there')
from brightpipe.steps import imaging as _im
import numpy as _np
_u, _v = _im.uv_points(_np.array([10.0, 10.1, 10.2, 55.0]), _np.array([-3.0, -3.1, -2.9, 7.0]))
check(len(_u) == 2 and set(zip(_u.tolist(), _v.tolist())) == {(10.0, -3.0), (55.0, 7.0)} and len(_im.uv_points(_np.zeros(0), _np.zeros(0))[0]) == 0,
      'uv_points keeps one point per cell of UV_GRID megawavelengths')


# --- sky map: which calibrator a target takes its solutions from, and the projection
from brightpipe.plots import sky
scans = {1: {'field': 'CALA'}, 2: {'field': 'T1'}, 3: {'field': 'CALA'}, 4: {'field': 'T2'}, 5: {'field': 'CALB'}}
times = {1: (0, 60), 2: (70, 300), 3: (310, 370), 4: (380, 600), 5: (610, 670)}
roles = {'CALA': 'phase_cal', 'CALB': 'amp_cal', 'T1': 'science', 'T2': 'science'}
pairs = sky.nearest_calibrators(scans, times, roles)
check(pairs == {'T1': ['CALA'], 'T2': ['CALA', 'CALB']},
      'nearest_calibrators takes the calibrator scans nearest the start and the end of each target scan')
x, y = sky.project([271.0, 270.0], [-25.0, -24.0], 270.0, -25.0)
check(x[0] > 0.9 and abs(x[1]) < 1e-9 and abs(y[1] - 1.0) < 1e-3, 'project puts east at +x and north at +y, in degrees')
from brightpipe.plots.style import mpl as _mpl
_plt = _mpl()
_fig, _ax = _plt.subplots()
_center = {'inside': True, 'on_disk': True, 'class': 'Dual-Band Detection'}
_items = []
for _lr, _term, _chance in ((40.0, 0.8, 0.02), (2.0, 0.02, 0.01), (0.5, 0.005, 0.01), (1e-5, 1e-7, 0.01)):
    _items.append(({'field': 'F', 'class': 'Dual-Band Detection', 'lr': _lr, 'position_term': _term,
                    'expected_chance': _chance}, _center))
_names, _marks, _ = sky.terms_panel(_ax, _items, cutoff=1.0)
_low = _ax.get_ylim()[0]
_all, _, _ = sky.terms_panel(_fig.add_subplot(), _items)
_plt.close(_fig)
check(abs(_low - 0.02 / sky.CUTOFF_ROOM) < 1e-12 and len(_marks) == 3 and len(_all) == 4,
      'the terms panel ends a set factor under the lowest term that passes; a source further down is not drawn')
ra, dec = sky.galactic_to_icrs(0.0, 0.0)
check(abs(ra - 266.405) < 0.01 and abs(dec + 28.936) < 0.01, 'galactic_to_icrs puts the Galactic center at 17h45.6m -28.94')
from brightpipe import layout as _layout
check(_layout.plot('tsys', 'apriorical') == os.path.join('plots', '05_tsys.png')
      and _layout.plot('fermi', 'association') == os.path.join('plots', '12_fermi.png'),
      'layout.plot numbers a plot by the step that first makes it')

# --- one fill rule for the classes on every plot
from brightpipe.plots import style as _style, images as _images
check(_style.class_fill(_cat.DUAL, 'k') == {'mfc': 'k'} and _style.class_fill(_cat.SINGLE, 'k')['fillstyle'] == 'left'
      and _style.class_fill('none', 'k') is None,
      'class_fill: full and half for the two found classes, nothing for the rest')
check(_images.class_marker('none', 'k')['ms'] == _images.QUIET_MS and _images.class_marker(_cat.SINGLE, 'k')['ms'] == _images.FOUND_MS
      and sky.center_style({'inside': True, 'on_disk': True, 'class': _cat.SINGLE})['fillstyle'] == 'left',
      'the catalog scatter plots and the sky plots take the same fill; a field with nothing found is a small dot')
