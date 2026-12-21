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
from brightpipe import shortlist as _short, rollup as _roll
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
weak = [dict(_scored('A', 'P001P00', 'F1', None, None), joint_snr=5.2), dict(_scored('B', 'P001P00', 'F1', 6.5, 0.4), joint_snr=6.1),
        dict(_scored('A', 'P002P00', 'F2', None, None), joint_snr=5.1), dict(_scored('B', 'P002P00', 'F2', None, None), joint_snr=5.6),
        dict(_scored('A', 'P003P00', 'F3', None, None), joint_snr=None), dict(_scored('B', 'P003P00', 'F3', None, None), joint_snr=4.0)]
_short.mark_repeats(weak)
check([r['repeat_of'] for r in weak] == ['B P001P00', '', 'B P002P00', '', 'B P003P00', ''],
      'a field with nothing found gives way to the session that found a source there, the weaker of two empty '
      'images to the stronger, and a center with no image to one that has it')
none_given = [_scored('A', 'P001P00', 'F1', 9.0, 5.0), _scored('A', 'P002P00', 'F2', 8.0, 2.0)]
_short.mark_repeats(none_given)
_short.apply_cutoff(none_given, None)
check([r['passes'] for r in none_given] == [False, False] and [r['rank_in_fermi'] for r in none_given] == [1, 1]
      and none_given[0]['lr_cutoff'] is None,
      'without a cutoff no source passes, and the sources are still ranked')
sl_columns = _short.table_columns()
check(_tables.names(sl_columns) == _short.COLUMNS and all(len(c) == 4 and c[3] for c in sl_columns),
      'every column of the shortlist tables has a description, taken from the session tables or its own')
with tempfile.TemporaryDirectory() as tmp:
    rows[1].update({'lower_flux': 3e-3, 'lower_flux_err': 1e-4, 'lower_is_limit': False,
                    'upper_flux': 1.2e-3, 'upper_is_limit': True, 'note': 'upper: 6 sigma limit, nothing counted'})
    sl_cards = _roll.header_cards(['A', 'B'], 2.0, os.path.join(tmp, 'fermi.fits'), (6.0, 5.0))
    sl_every = os.path.join(tmp, 'scored.fits')
    sl_short = os.path.join(tmp, 'shortlist.fits')
    _tables.write_fits(sl_every, sl_columns, rows, sl_cards)
    _tables.write_fits(sl_short, sl_columns, [r for r in rows if r['passes']], sl_cards)
    _tables.write_fits(os.path.join(tmp, 'empty.fits'), sl_columns, [], sl_cards)
    sl_back = _Table.read(sl_every)
    sl_passed = _Table.read(sl_short)
    check(sl_back.colnames == _short.COLUMNS and sl_passed.colnames == sl_back.colnames and len(sl_back) == 5
          and [str(f) for f in sl_passed['field']] == [str(f) for f in sl_back['field'][sl_back['passes']]]
          and len(_Table.read(os.path.join(tmp, 'empty.fits'))) == 0,
          'the shortlist is the scored rows that pass, under the columns of its description; one with no rows still writes')
    check(str(sl_back['lower_flux'].unit) == 'Jy' and str(sl_back['sep_arcmin'].unit) == 'arcmin'
          and sl_back['lr'].description.startswith('likelihood ratio') and sl_back['passes'].description
          and sl_back.meta['SESSIONS'] == 'A B' and sl_back.meta['LRCUTOFF'] == 2.0 and sl_back.meta['FERMI'] == 'fermi.fits'
          and sl_back.meta['RADESYS'] == 'ICRS' and sl_back.meta['CREATOR'].startswith('brightpipe ')
          and sl_back.meta['DETSNR'] == 6.0 and sl_back.meta['FITSNR'] == 5.0 and 'THRESH' not in sl_back.meta
          and tmp not in repr(sl_back.meta),
          'the FITS tables carry units, descriptions, and a header that names the code, the sessions, the cutoff, '
          'the thresholds and the Fermi catalog by its name alone')
    no_cut = dict((card[0], card[1]) for card in _roll.header_cards(['A'], None, 'fermi.fits', None))
    check('LRCUTOFF' not in no_cut and 'DETSNR' not in no_cut and no_cut['THRESH'] == 'see sessions.fits',
          'a header says nothing of a cutoff that was not given, and points to sessions.fits when the thresholds '
          'of the sessions are not one pair')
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
          'the rollup reads the session folders whose catalog step is complete and names the others, '
          'one left half-rerun with an old catalog on disk among them')
    check(_short.session_lines([('BB435B', 'read'), ('BB435O', 'read')], waiting)
          == ['BB435A: ' + _short.LEFT_OUT, 'BB435B: read', 'BB435C: ' + _short.LEFT_OUT, 'BB435O: read'],
          'the sessions get a line each in one list by name, the ones left out in their place')
    os.chdir(os.path.join(tmp, 'notes'))
    stopped = []
    for options in ([], ['--lr', '2']):
        try:
            _roll.main(options)
            stopped.append('')
        except SystemExit as e:
            stopped.append(str(e))
    os.chdir(os.path.abspath(PKG_ROOT))
    check(all(text.startswith("not running where I'd expect to") for text in stopped)
          and not os.path.exists(os.path.join(tmp, 'notes', _roll.FOLDER)) and not hasattr(_short, 'main'),
          'run in a folder without session folders, the rollup says so, stops and writes nothing; '
          'the shortlist has no command of its own')
# --- the rollup over two small sessions with known answers (CASA-free). The rows of the field catalogs are
# made by the catalog step's own field_row_for, and state.json and splits.json are written by the context.
import io, contextlib
from brightpipe import schedule as _sched, catalog_columns as _columns, provenance as _prov, classes as _classes
ON = ('1339+109', '13:42:00.0000', '+10:42:00.000')          # the pointing both sessions share
P00 = ('P173p00', '13:42:00.0000', '+10:42:00.000')          # inside the ellipse
P01 = ('P173p01', '13:42:06.0000', '+10:43:30.000')          # inside
P02 = ('P173p02', '13:42:00.0000', '+10:38:00.000')          # outside
P04 = ('P173p04', '13:42:00.0000', '+10:42:00.000')          # the position of P00 again
P05 = ('P173p05', '13:42:03.0000', '+10:44:00.000')          # inside
P06 = ('P173p06', '13:42:08.0000', '+10:42:30.000')          # inside
OFF = ('1340+108', '13:42:30.0000', '+10:50:00.000')         # a second pointing, of the second session only
Q00 = ('P174p00', '13:42:30.0000', '+10:50:00.000')          # outside
def _key_text(code, pointings):
    """A key file: ``pointings`` = [(pointing, [its centers])], each (name, RA, DEC) as a key writes them"""
    lines = [f"expcode  = '{code}'", 'srccat /']
    for pointing, centers in pointings:
        lines.append(f"source='{pointing[0]}'  RA={pointing[1]}  DEC={pointing[2]}  EQUINOX='J2000' // TAG")
        for name, ra, dec in centers:
            lines.append(f"source='{name}'   RA={ra}  DEC={dec}  EQUINOX='J2000' // V1Q {name}")
    lines += ["source='0000+000'  RA=00:00:00.0000  DEC=+00:00:00.000  EQUINOX='J2000' // CAL", 'endcat /', 'pcenters /']
    for pointing, centers in pointings:
        lines.append(f"name='{pointing[0]}_pcn' sources=" + ','.join(f"'{c[0]}'" for c in centers) + ' /')
    lines += ['endcent /', "  source= 0000+000  dwell=   30.0  centers='' / ! scan 1 num_sta 8 object: primary target phase calibrator prior"]
    for k, (pointing, centers) in enumerate(pointings):
        lines.append(f"  source= {pointing[0]}  dwell=  210.0  centers='{pointing[0]}_pcn' / ! scan {k + 2} num_sta 8 object: primary target")
    return '\n'.join(lines) + '\n'
def _joint(snr, neg, lower, upper, east=30.0, north=40.0):
    """What imaging records of the joint image of a field, the fit of each band in sigma of an rms of 1e-4"""
    fit = {'lower': {'flux': lower * 1e-4, 'moved_mas': [0.2, -0.1]}, 'upper': {'flux': upper * 1e-4, 'moved_mas': [0.2, -0.1]}}
    return {'bands': ['lower', 'upper'], 'snr': snr, 'neg_snr': neg, 'rms': 7e-5, 'peak': snr * 7e-5, 'pixel': [100, 100],
            'offset_mas': [east, north], 'beam': [1.5, 4.0, 10.0], 'cell': 0.3, 'imsize': 6668, 'fit': fit,
            'cleaned': snr >= _classes.DETECT_SNR, 'cutout_blc': [0, 0], 'fits': 'images/not_kept.fits'}
CLEAN = {'brightpipe': '0.3', 'commit': 'abc1234', 'modified': False, 'casa': '6.7.6'}
def _session(folder, code, pointings, imaged, thresholds, catalog_commit='abc1234', flagged=None):
    """A session folder as the pipeline leaves one. ``imaged`` = {field in the data: the record of its joint
    image, None where it has no image}; a center of the key that is not named there is not in the data."""
    run = os.path.join(folder, code)
    for sub in ('input', 'catalog', 'reports'):
        os.makedirs(os.path.join(run, sub))
    key_path = os.path.join(run, 'input', f'{code.lower()}_mpc.key')
    with open(key_path, 'w') as f:
        f.write(_key_text(code, pointings))
    ctx = PipelineContext(run)
    ctx.fields = _sched.fields_from_key(key_path)
    ctx.session_code = code
    ctx.observation = {'start': '2026/01/02/03:04:05', 'antennas': ['BR', 'FD', 'HN', 'KP', 'LA', 'MK', 'NL', 'OV']}
    ctx.detections = {}
    rows, bands = [], []
    for name, info in ctx.fields.items():
        field = _sched.normalize(name)                  # the correlator writes the names in upper case
        if field not in imaged:
            continue
        record = imaged[field]
        skipped = None
        if record is None:
            skipped = '3 usable antennas, 4 needed'
            if info['duplicate_of']:
                skipped = f"duplicate phase center of {info['duplicate_of']}"
        else:
            record['radec'] = [info['ra'], info['dec']]
        subbands = {}
        for subband, freq in (('lower', 4.4e9), ('upper', 7.6e9)):
            split = {'subband': subband, 'ra': info['ra'], 'dec': info['dec'], 'freq': freq, 'flagged': 0.2,
                     'n_ant': 8 if record or info['duplicate_of'] else 3, 'duplicate_of': info['duplicate_of'],
                     'pointing_offset_arcmin': info['pointing_offset_arcmin'], 'skipped': skipped}
            if record:
                split.update(rms=1e-4, box_arcsec=1.0)
            subbands[subband] = split
            bands.append(_tables.row(_columns.SPLIT_COLUMNS, {'session': code, 'field': field, 'subband': subband}))
        ctx.sources[field] = subbands
        ctx.detections[field] = record
        rows.append(_cat.field_row_for(ctx, field, subbands, record))
    _cat.cluster(rows)
    cals = [_tables.row(_columns.CAL_COLUMNS, {'session': code, 'field': '0000+000', 'subband': subband, 'role': 'phase_cal',
                                               'flux_center': 1.0}) for subband in ('lower', 'upper')]
    for name, table, lines in (('catalog_fields', _columns.FIELD_TABLE, rows), ('catalog', _columns.SPLIT_TABLE, bands),
                               ('calibrators', _columns.CAL_TABLE, cals)):
        _tables.write(os.path.join(run, 'catalog', f'{name}.ecsv'), table, lines)
    if flagged:
        with open(os.path.join(run, _layout.FLAG_REPORT), 'w') as f:
            json.dump([{'stage': stage, 'total': total} for stage, total in flagged.items()], f)
    for step in _prov.CODE_STEPS:
        ctx.ran[step] = dict(CLEAN, commit='abc1234' if step == 'imaging' else catalog_commit)
    ctx.thresholds = thresholds
    ctx.status = {'imaging': True, 'catalog': True, 'association': True}
    ctx.save()
    return run
from brightpipe import layout as _layout
with tempfile.TemporaryDirectory() as tmp:
    survey = os.path.join(tmp, 'survey')
    os.makedirs(survey)
    one = _Table({'Source_Name': ['4FGL J1342.0+1043'], 'RAJ2000': [205.52], 'DEJ2000': [10.72],
                  'Conf_68_SemiMajor': [0.05], 'Conf_68_SemiMinor': [0.04], 'Conf_68_PosAng': [30.0],
                  'Conf_95_SemiMajor': [0.08], 'Conf_95_SemiMinor': [0.065], 'Conf_95_PosAng': [30.0]})
    one['RAJ2000'].unit = 'deg'; one['DEJ2000'].unit = 'deg'
    fermi = os.path.join(tmp, 'fermi.fits'); one.write(fermi)
    chosen = os.path.join(tmp, 'chosen.fits')
    _Table({'Vname': ['on P00'], 'RA': [205.5], 'DEC': [10.7]}).write(chosen)
    now = {'detect_snr': _classes.DETECT_SNR, 'fit_snr': _classes.FIT_SNR}
    # X: a dual-band source, an empty field, a single-band source just over the threshold and outside the ellipse,
    # a duplicate of the first, a center without the antennas for an image, and one that is not in the data
    _session(survey, 'BB435X', [(ON, [P00, P01, P02, P04, P05, P06])],
             {'P173P00': _joint(12.0, 6.4, 9.0, 7.0), 'P173P01': _joint(5.2, 5.6, 3.9, 2.9, east=-310.0, north=120.0),
              'P173P02': _joint(6.3, 4.8, 5.5, 3.0), 'P173P04': None, 'P173P05': None},
             now, flagged={'importdata': 0.12, 'quack': 0.13, 'tfcrop': 0.15, 'applycal': 0.22, 'rflag': 0.25})
    # Y, cataloged again under a later commit and before the step kept its thresholds: nothing found anywhere,
    # at two places X has too and at one of its own
    _session(survey, 'BB435Y', [(ON, [P00, P01]), (OFF, [Q00])],
             {'P173P00': _joint(5.7, 6.1, 3.5, 3.1), 'P173P01': _joint(4.9, 5.1, 3.0, 2.0), 'P174P00': _joint(5.4, 5.5, 3.2, 2.2)},
             None, catalog_commit='def5678')
    os.makedirs(os.path.join(survey, 'BB435Z'))               # a session that has run, without a catalog yet
    json.dump({'status': {'imaging': True}}, open(os.path.join(survey, 'BB435Z', 'state.json'), 'w'))
    out = os.path.join(survey, _roll.FOLDER)
    os.makedirs(out)
    for name in ('shortlist.fits', 'shortlist.pdf', 'notes.txt'):      # what an earlier run with a cutoff left, and a file of one's own
        open(os.path.join(out, name), 'w').close()
    os.chdir(survey)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        centers = _roll.main(['--fermi', fermi, '--selected', chosen])
    check(sorted(os.listdir(out)) == ['bands.fits', 'calibrators.fits', 'notes.txt', 'phase_centers.fits', 'sessions.fits',
                                      'snr_hist.png', 'summary.md'],
          'without a cutoff the rollup writes its tables, the histogram and summary.md and no shortlist; the shortlist '
          'an earlier run left is removed, and a file that is not its own stays')
    back = _Table.read(os.path.join(out, 'phase_centers.fits'))
    def _cell(session, field, column):
        """A cell of phase_centers.fits as read back; None where it is blank"""
        for line in back:
            if str(line['session']) == session and str(line['field']) == field:
                value = line[column]
                if getattr(back[column], 'mask', None) is not None and back[column].mask[line.index]:
                    return None
                return value.item() if hasattr(value, 'item') else value
        raise KeyError((session, field))
    def _column(column):
        return [_cell(str(line['session']), str(line['field']), column) for line in back]
    check(back.colnames == _roll.PHASE_COLUMNS and len(back) == 9
          and [(str(line['session']), str(line['field'])) for line in back]
          == [('BB435X', f'P173P0{k}') for k in (0, 1, 2, 4, 5, 6)]
          + [('BB435Y', 'P173P00'), ('BB435Y', 'P173P01'), ('BB435Y', 'P174P00')],
          'phase_centers.fits has a row per scheduled phase center of every session, found or not')
    check(_column('status') == ['imaged', 'imaged', 'imaged', 'duplicate of P173P00', 'no data', 'not in the data',
                                'imaged', 'imaged', 'imaged']
          and _column('on_disk') == [True] * 5 + [False] + [True] * 3,
          'status says in plain words why a center has no image: a duplicate, no data, or not in the data')
    check(_column('ellipse') == ['inside', 'inside', 'outside', 'inside', 'inside', 'inside', 'inside', 'inside', 'outside']
          and set(_column('fermi')) == {'4FGL J1342.0+1043'} and _cell('BB435X', 'P173P02', 'ellipse_dist') > 1
          and _cell('BB435X', 'P173P06', 'ellipse_dist') < 1 and abs(_cell('BB435X', 'P173P06', 'pc_ra') - 205.53333) < 1e-4
          and _cell('BB435X', 'P173P06', 'vlass') == 'V1Q P173p06' and _cell('BB435X', 'P173P06', 'class') is None,
          'every center, in the data or not, is placed against the ellipse of the Fermi source its pointing was aimed at')
    check(_column('repeat_of') == [None, None, None, 'BB435X P173P00', None, None, 'BB435X P173P00', 'BB435X P173P01', None],
          'a place counts once over all centers: the duplicate and the other session\'s empty image name the row that stays')
    check((_cell('BB435X', 'P173P01', 'peak_east_mas'), _cell('BB435X', 'P173P01', 'peak_north_mas')) == (-310.0, 120.0)
          and _cell('BB435X', 'P173P01', 'offset_mas') is None and _cell('BB435X', 'P173P00', 'offset_mas') == 50.0
          and _cell('BB435X', 'P173P01', 'box_arcsec') == 1.0 and _cell('BB435X', 'P173P01', 'imsize') == 6668
          and abs(_cell('BB435X', 'P173P01', 'cell_mas') - 0.3) < 1e-9 and _cell('BB435X', 'P173P01', 'beam_major_mas') == 4.0
          and _cell('BB435X', 'P173P01', 'beam_minor_mas') == 1.5 and _cell('BB435X', 'P173P04', 'peak_east_mas') is None
          and _cell('BB435X', 'P173P05', 'imsize') is None,
          'where the brightest pixel sat, the box, the image and its beam are there for every imaged field, with a '
          'source or without, and blank for a center with no image')
    scored = [k for k, value in enumerate(_column('lr')) if value is not None]
    check(scored == [0, 2] and _column('fermi_scored') == ['4FGL J1342.0+1043', None, '4FGL J1342.0+1043'] + [None] * 6
          and _cell('BB435X', 'P173P00', 'lr') > 0.5 > _cell('BB435X', 'P173P02', 'lr')
          and _column('rank_in_fermi') == [1, None, 2] + [None] * 6 and not any(_column('passes'))
          and _column('lr_cutoff') == [None] * 9 and _cell('BB435X', 'P173P00', 'expected_chance') > 0,
          'the score of a source is in its row and blank for a field without one; without a cutoff none passes')
    check(back.meta['SESSIONS'] == 'BB435X BB435Y' and 'LRCUTOFF' not in back.meta and back.meta['THRESH'] == 'see sessions.fits'
          and back.meta['FERMI'] == 'fermi.fits' and tmp not in repr(back.meta) and str(back['peak_east_mas'].unit) == 'mas'
          and back['status'].description.startswith("'imaged'") and back['fermi_scored'].description,
          'its header names the sessions and no cutoff, and its own columns carry a unit and a description')
    listed = _Table.read(os.path.join(out, 'sessions.fits'))
    x, y = listed[0], listed[1]
    check(listed.colnames == _tables.names(_roll.SESSION_TABLE) and [str(s) for s in listed['session']] == ['BB435X', 'BB435Y']
          and [int(x[c]) for c in ('antennas', 'fermi_fields', 'phase_centers', 'in_data', 'imaged', 'dual', 'single',
                                   'nothing_found', 'duplicates', 'no_data')] == [8, 1, 6, 5, 3, 1, 1, 1, 1, 1]
          and [int(y[c]) for c in ('phase_centers', 'in_data', 'imaged', 'dual', 'single', 'nothing_found', 'duplicates',
                                   'no_data')] == [3, 3, 3, 0, 0, 3, 0, 0]
          and (float(x['empty_max_snr']), float(x['empty_max_neg_snr'])) == (5.2, 5.6)
          and (float(y['empty_max_snr']), float(y['empty_max_neg_snr'])) == (5.7, 6.1)
          and abs(float(x['joint_rms']) - 7e-5) < 1e-12 and abs(float(x['lower_rms']) - 1e-4) < 1e-12
          and str(x['observed']) == '2026/01/02/03:04:05',
          'sessions.fits counts the phase centers of each session by what became of them, with its noise extremes')
    check([float(x[f'flagged_{stage}']) for stage in _roll.FLAG_STAGES] == [0.12, 0.15, 0.22, 0.25]
          and bool(listed['flagged_rflag'].mask[1])
          and (float(x['detect_snr']), float(x['fit_snr'])) == (_classes.DETECT_SNR, _classes.FIT_SNR)
          and bool(listed['detect_snr'].mask[1]) and str(x['code']) == 'brightpipe 0.3 (abc1234)' and str(x['casa']) == '6.7.6'
          and str(y['code']) == 'imaging: brightpipe 0.3 (abc1234); catalog, association: brightpipe 0.3 (def5678)',
          'and what it was made under: the flagged fraction after four stages, the code of its steps, and the thresholds '
          'of its catalog, blank for a session cataloged before they were kept')
    check(_roll.noise_peaks(centers, 6.0) == {'fields': 4, 'levels': (5.0, 5.5, 6.0), 'peak': 5.7, 'negative': 6.1,
                                              'peaks': [3, 1, 0], 'negatives': [4, 3, 1]}
          and [(r['session'], r['field']) for r in _roll.near_threshold(centers, 6.0)] == [('BB435X', 'P173P02')],
          'the noise peaks are counted over the fields with nothing found, every image of them, and not over a field '
          'with a source (its negative of 6.4 is left out); the one source within a sigma of the threshold is listed')
    check(_roll.detection_rate(centers, 'inside') == (1, 2, 1, 6) and _roll.detection_rate(centers, 'outside') == (1, 2, 1, 2),
          'in the rates a place counts once and only with an image: 1 of 2 inside, against 1 of 6 when the duplicate, '
          'the center without data and the second session\'s images are counted too')
    text = open(os.path.join(out, 'summary.md'), encoding='utf-8').read()
    check('| all | 4 | 5.70 | 6.10 | 3 | 1 | 0 | 4 | 3 | 1 |' in text and '| BB435X | 1 | 5.20 | 5.60 | 1 | 0 | 0 | 1 | 1 | 0 |' in text
          and '| all | 1 of 2 | 1 of 6 | 1 of 2 | 1 of 2 |' in text and '| BB435Y | 0 of 2 | 0 of 2 | 0 of 1 | 0 of 1 |' in text
          and '- BB435X P173P02: Single-Band Detection, 6.30 sigma, 50 mas from the phase center' in text
          and 'No cutoff was given, so no shortlist was written.' in text and '## Shortlist' not in text
          and f'- BB435Z: {_short.LEFT_OUT}' in text and '- `phase_centers.fits`: 9 rows' in text and 'shortlist.fits' not in text
          and tmp not in text,
          'summary.md has the counts, the session left out and the files of the run, and no path')
    check('**Warning: no thresholds on record for BB435Y' in text and '**Warning: these sessions cannot be said to come from '
          'one version of the code' in text and 'warning: no thresholds on record for BB435Y' in said.getvalue()
          and 'no cutoff given (--lr): no shortlist written' in said.getvalue() and f'BB435Z: {_short.LEFT_OUT}' in said.getvalue(),
          'a session without thresholds on record, and sessions whose steps ran under different code, are warned of '
          'in summary.md and on the terminal')
    check(len(_Table.read(os.path.join(out, 'bands.fits'))) == 16 and len(_Table.read(os.path.join(out, 'calibrators.fits'))) == 4
          and _Table.read(os.path.join(out, 'bands.fits')).colnames == _columns.SPLIT_COLUMNS,
          'bands.fits and calibrators.fits are the tables of every session, one after the other')

    with contextlib.redirect_stdout(io.StringIO()) as said:
        _roll.main(['--lr', '0.5', '--fermi', fermi, '--selected', chosen])
    os.chdir(os.path.abspath(PKG_ROOT))
    short = _Table.read(os.path.join(out, 'shortlist.fits'))
    back = _Table.read(os.path.join(out, 'phase_centers.fits'))
    check(sorted(os.listdir(out)) == ['bands.fits', 'calibrators.fits', 'notes.txt', 'phase_centers.fits', 'sessions.fits',
                                      'shortlist.fits', 'shortlist.pdf', 'snr_hist.png', 'summary.md']
          and os.path.getsize(os.path.join(out, 'shortlist.pdf')) > 1000,
          'with a cutoff the shortlist table and its pages are written beside the rest')
    check(short.colnames == _short.COLUMNS and [(str(r['session']), str(r['field'])) for r in short] == [('BB435X', 'P173P00')]
          and short.meta['LRCUTOFF'] == 0.5 and back.meta['LRCUTOFF'] == 0.5
          and _column('passes') == [True] + [False] * 8 and _column('lr_cutoff') == [0.5] * 9
          and float(short['lr'][0]) == _cell('BB435X', 'P173P00', 'lr'),
          'the shortlist is the rows of phase_centers.fits that pass, under the columns it always had')
    text = open(os.path.join(out, 'summary.md'), encoding='utf-8').read()
    check('Cutoff: LR 0.5.' in text and '## Shortlist at LR 0.5' in text and '- sources at the cutoff or above: 1' in text
          and '- Fermi sources they belong to: 1' in text and '- Fermi sources with more than one of them: 0' in text
          and f"(sum of expected_chance): {float(short['expected_chance'][0]):.2f}" in text and '- `shortlist.pdf`' in text
          and 'BB435X: 1 Fermi fields, 5 phase centers in the data, 2 sources found, 2 scored, 1 at LR 0.5 or more' in said.getvalue(),
          'summary.md then counts the shortlist and sums the chance sources expected among it')
def _kept(code, thresholds, commit='abc1234'):
    """A session as warnings() reads one"""
    ctx = types.SimpleNamespace(thresholds=thresholds, ran={step: dict(CLEAN, commit=commit) for step in _prov.CODE_STEPS})
    return {'code': code, 'ctx': ctx}
lower = dict(now, detect_snr=_classes.DETECT_SNR - 0.5)
alike = [_kept('A', now), _kept('B', dict(now))]
mixed = [_kept('A', now), _kept('B', lower), _kept('C', lower)]
said = _roll.warnings(mixed)
check(_roll.warnings(alike) == [] and _roll.common_thresholds(alike) == (_classes.DETECT_SNR, _classes.FIT_SNR)
      and _roll.common_thresholds(mixed) is None and len(said) == 2
      and said[0] == 'the sessions were cataloged under different thresholds: A at 6 and 5; B, C at 5.5 and 5'
      and said[1] == 'B, C cataloged at 5.5 and 5; classes.py now has 6 and 5'
      and len(_roll.warnings([_kept('A', now), _kept('B', now, commit='def5678')])) == 1
      and _roll.warnings([_kept('A', None)]) == ['no thresholds on record for A, cataloged before the step kept them: '
                                                 'rerun with -f catalog to record them'],
      'sessions cataloged under one pair of thresholds and one code raise nothing; a different pair, a pair that is '
      'no longer the one in classes.py, and different code each get a line')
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
