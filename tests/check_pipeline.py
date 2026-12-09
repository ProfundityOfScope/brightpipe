import os, sys, json, types, tempfile, importlib

PKG_ROOT = sys.argv[1]
sys.path.insert(0, PKG_ROOT)

# Stub the CASA-only deps so step modules import without CASA
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)

from brightpipe.config import Config
from brightpipe.context import PipelineContext, CalTable

def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)

# --- all step modules import
for name in Config().steps:
    importlib.import_module(f'brightpipe.steps.{name}')
print('PASS all step modules import')

with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435C')
    os.makedirs(run)
    elsewhere = os.path.join(tmp, 'elsewhere')
    os.makedirs(elsewhere)
    os.chdir(elsewhere)   # never cd into the run dir

    # --- first load writes config.json from defaults
    ctx = PipelineContext.load(run)
    check(os.path.exists(os.path.join(run, 'config.json')), 'config.json created on first load')
    check(ctx.workdir == run, 'workdir is absolute')
    check(ctx.config.chan_avg == 32, 'averaging default is 32 channels')
    check('steps' in json.load(open(os.path.join(run, 'config.json'))), 'steps serialized')

    # --- ms property before import
    try:
        ctx.ms
        check(False, 'ctx.ms raises before importdata')
    except RuntimeError as e:
        check('importdata' in str(e), 'ctx.ms raises a useful error before importdata')

    # --- simulate steps storing relative paths
    ctx.session_id = 'BB435C'
    ctx.session_ms = 'ms/obs.ms'
    ctx.register(CalTable('cal/cal.acc', 'nearest', [], 'accor'))
    ctx.register(CalTable('cal/cal.sbd', 'nearest', [], 'sbd'))
    ctx.refant = 'PT'
    ctx.mark_complete('prepwork')
    ctx.sources = {'P173P00': {'lower': {'fits': 'results/P173P00/lower/P173P00.fits'}}}
    ctx.save()

    state = json.load(open(os.path.join(run, 'state.json')))
    check(state['state']['session_ms'] == 'ms/obs.ms', 'state.json keeps session_ms relative')
    check(state['caltables'][0]['table'] == 'cal/cal.acc', 'state.json keeps caltable paths relative')
    check(state['config']['file'] == 'config.json' and state['config']['sha256'] == ctx.config.digest()
          and state['config']['values'] == ctx.config.to_dict(),
          'state.json carries the config digest and values')
    check(len(state['config']['sha256']) == 64, 'digest is a full sha256 hex')

    # --- digest ignores formatting, tracks values
    cfg_path = os.path.join(run, 'config.json')
    d0 = ctx.config.digest()
    raw = json.load(open(cfg_path))
    json.dump(dict(reversed(list(raw.items()))), open(cfg_path, 'w'), indent=8)   # reorder + reindent
    from brightpipe.config import Config as _C
    check(_C.load(cfg_path).digest() == d0, 'digest unchanged by key order / whitespace')
    raw2 = dict(raw); raw2['chan_avg'] = 16
    check(_C.from_dict(raw2).digest() != d0, 'digest changes when a value changes')
    json.dump(raw, open(cfg_path, 'w'), indent=2)

    # --- reload from a different cwd resolves absolute
    ctx2 = PipelineContext.load(run)
    check(ctx2.ms == os.path.join(run, 'ms/obs.ms'), 'ctx.ms resolves against workdir, not cwd')
    args = ctx2.apply_args()
    check(args['gaintable'] == [os.path.join(run, 'cal/cal.acc'),
                                os.path.join(run, 'cal/cal.sbd')],
          'apply_args resolves caltables to absolute paths in order')
    check(args['interp'] == ['nearest', 'nearest'] and args['spwmap'] == [[], []], 'apply_args interp/spwmap preserved')
    check(ctx2.apply_args(include=('accor',))['gaintable'] == [os.path.join(run, 'cal/cal.acc')], 'apply_args include picks the named tables')
    try:
        ctx2.apply_args(include=('accor', 'gff'))
        check(False, 'apply_args include refuses an unregistered table')
    except RuntimeError as e:
        check('gff' in str(e), 'apply_args include refuses an unregistered table')
    check(ctx2.refant == 'PT' and ctx2.is_complete('prepwork'), 'free-form state and status survive reload')
    check(ctx2.path(ctx2.sources['P173P00']['lower']['fits']).startswith(run), 'ctx.path on sources entries')
    print('     repr:', repr(ctx2))

    # --- editing config.json then loading warns about drift
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PipelineContext.load(run)
    check('changed' not in buf.getvalue(), 'no drift warning when config is untouched')

    d = json.load(open(cfg_path)); d['time_avg'] = '4s'; d['manual_flags'] = ["mode='manual' antenna='BR'"]
    json.dump(d, open(cfg_path, 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ctx3 = PipelineContext.load(run)
    check('config.json changed since state.json' in buf.getvalue(), 'drift warning fires on a value change')
    check('time_avg' in buf.getvalue() and 'manual_flags' in buf.getvalue() and '-f importdata' in buf.getvalue(),
          'drift warning names the changed keys and the earliest step to rerun from')
    check(ctx3.config.time_avg == '4s', 'live config.json wins over stored digest')
    ctx3.save()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PipelineContext.load(run)
    check('changed' not in buf.getvalue(), 'save refreshes the stored digest; warning clears')

    # --- restart_from marks a step and everything after it incomplete, keeps the rest
    from brightpipe import pipeline as _pipe
    ctxr = PipelineContext.load(run)
    for n in ('prepwork', 'importdata', 'fixgains', 'flagging', 'apriorical'):
        ctxr.mark_complete(n)
    import unittest.mock as _mock
    with _mock.patch.object(_pipe.importlib, 'import_module', side_effect=lambda name: _mock.Mock(run=lambda c: None, REQUIRES=(), CALTABLES=(), FLAG_STAGES=())):
        with contextlib.redirect_stdout(io.StringIO()):
            out = _pipe.main(run, restart_from='flagging')
    st = json.load(open(os.path.join(run, 'state.json')))['status']
    check(st['importdata'] and st['flagging'] and st['apriorical'], 'restart_from reran the later steps and kept importdata complete')
    try:
        _pipe.main(run, restart_from='nonexistent'); check(False, 'restart_from rejects unknown step')
    except ValueError as e:
        check('nonexistent' in str(e), 'restart_from rejects an unknown step')
    # preconditions: apriorical without flagging is refused, nothing runs
    ctxp = PipelineContext.load(run); ctxp.status = {'prepwork': True, 'importdata': True, 'fixgains': True}; ctxp.save()
    ctxp.config.steps = ['prepwork', 'importdata', 'fixgains', 'apriorical']   # flagging left out on purpose
    ctxp.config.save(cfg_path)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _pipe.main(run, restart_from='apriorical')
        check(False, 'precondition enforced')
    except RuntimeError as e:
        check("'flagging'" in str(e) and 'apriorical' in str(e), 'main refuses a step whose REQUIRES are incomplete, naming them')
    ctxp.config.steps = Config().steps; ctxp.config.save(cfg_path)
    from brightpipe.steps import apriorical as _ap, prepwork as _pw
    check(_ap.REQUIRES == ('fixgains', 'flagging') and _pw.REQUIRES == (), 'REQUIRES tuples present')

    # --- restart keeps config, drops state
    ctx4 = PipelineContext.load(run, restart=True)
    check(ctx4.config.time_avg == '4s' and not ctx4.status, 'restart keeps config, drops status')

    # --- validate
    ctx4.config.validate()
    print('PASS default config validates')
    check('fixgains' in ctx4.config.steps and ctx4.config.steps.index('fixgains') == ctx4.config.steps.index('importdata') + 1, 'fixgains runs right after importdata by default')
    bad = Config(); bad.steps = ['prepwork', 'nonexistent']
    try:
        bad.validate(); check(False, 'validate rejects unknown step')
    except ValueError as e:
        check('nonexistent' in str(e), 'validate rejects unknown step')
    # --- unknown key in config.json is an error (typo protection)
    d['tsys_clipp'] = [0, 1000]
    json.dump(d, open(cfg_path, 'w'))
    try:
        PipelineContext.load(run); check(False, 'unknown config key rejected')
    except KeyError as e:
        check('tsys_clipp' in str(e), 'unknown config key rejected with its name')
    del d['tsys_clipp']; json.dump(d, open(cfg_path, 'w'))

    # --- a new session directory gets the defaults
    run3 = os.path.join(tmp, 'BB435E'); os.makedirs(run3)
    ctx6 = PipelineContext.load(run3)
    check(ctx6.config.time_avg == '2s' and os.path.exists(os.path.join(run3, 'config.json')),
          'a new session directory gets config.json from the defaults')

    # --- field roles come from the schedule (ctx.fields), overridable from config
    try:
        ctx6.role('P173P00'); check(False, 'role() raises before prepwork')
    except RuntimeError as e:
        check('prepwork' in str(e), 'role() raises a useful error before prepwork')
    ctx6.fields = {'P173p00': {'role': 'science', 'pointing': '1339+110'},
                   'J1342+1043': {'role': 'phase_cal', 'pointing': 'J1342+1043'},
                   'NRAO530 ': {'role': 'amp_cal', 'pointing': 'NRAO530'}}
    check(ctx6.is_science('P173P00') and not ctx6.is_science('J1342+1043'), 'is_science via schedule, case-insensitive')
    check(ctx6.is_calibrator('nrao530') and ctx6.role('unknown') is None, 'calibrator lookup ignores case/whitespace; unknown field has no role')
    check(ctx6.field_info('p173p00')['pointing'] == '1339+110', 'field_info by normalized name')
    ctx6.config.field_roles = {'J1342+1043': 'science'}
    check(ctx6.is_science('J1342+1043'), 'config.field_roles overrides the schedule')
    ctx6.config.field_roles = {}

    # --- refant priority is deterministic and in config order
    from brightpipe.steps.calibratorsearch import refant_priority
    present = ['SC', 'HN', 'NL', 'FD', 'LA', 'PT', 'KP', 'OV', 'BR', 'MK']
    r = refant_priority('KP', present)
    check(r == 'KP,FD,PT,LA,OV,NL,HN', f'refant_priority deterministic: {r}')
    r = refant_priority('KP', ['KP', 'FD', 'SC'])
    check(r == 'KP,FD', f'refant_priority restricted to present: {r}')

# --- globalfringefit helpers (CASA-free)
import math
from dataclasses import fields
from brightpipe.steps import globalfringefit as gff
check(gff.spw_ids('0~3') == [0, 1, 2, 3] and gff.spw_ids('4') == [4] and gff.spw_ids('0,2~3') == [0, 2, 3],
      'spw_ids parses ranges and lists')
check(gff.subband_spwmap({'lower': '0~3', 'upper': '4~7'}, 8) == [0, 0, 0, 0, 4, 4, 4, 4],
      'subband_spwmap points every spw at its subband head')
check(gff.subband_spwmap({'lower': '0~3'}, 8) == [0, 0, 0, 0, 4, 5, 6, 7],
      'subband_spwmap leaves spws outside any subband alone')
w = gff.search_windows()
check(w['delaywindow'] == [-20.0, 20.0]
      and all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(w['ratewindow'], [-2e-11, 2e-11])),
      'search_windows: delay window in ns, rate window converted ps/s -> s/s')
check(gff.GFF_INTERP == 'linear', 'GFF is applied with linear interpolation')
check([f.name for f in fields(Config) if f.name.startswith(('gff_', 'search_', 'core_', 'fallback_'))] == [],
      'no fringe-fit knobs in Config')

# --- bandpass scan selection (CASA-free)
from brightpipe.steps import bandpass as bp
def units(ants, spws=(0, 4)):
    return {(a, s) for a in ants for s in spws}
cands = {1: ('X', units([0, 1, 2]), 900.0), 2: ('X', units([0, 1, 2]), 880.0),
         5: ('Y', units([0, 1, 3]), 300.0), 7: ('Z', units([3]), 100.0)}
scans, left = bp.pick_scans(cands, units([0, 1, 2, 3]))
check(scans == [1, 2, 5] and not left,
      f'pick_scans: every scan of the best field (tie broken by scan count), then the best extra: {scans}')
scans, left = bp.pick_scans(cands, units([0, 1, 2, 3, 4]))
check(scans == [1, 2, 5] and left == units([4]), 'pick_scans reports the units no scan covers')
scans, left = bp.pick_scans({7: cands[7]}, units([3]))
check(scans == [7] and not left, 'pick_scans with a single candidate')

# --- flag versions: save replaces a same-named version, restore checks it exists
import brightpipe.flags as flags
calls = []
versions = ['Original', 'edges']
def fake_flagmanager(vis, mode, versionname=None):
    calls.append((mode, versionname))
    if mode == 'list':
        listing = {i: {'name': n} for i, n in enumerate(versions)}
        listing['MS'] = vis
        return listing
    if mode == 'delete':
        versions.remove(versionname)
    if mode == 'save':
        versions.append(versionname)
sys.modules['casatasks'].flagmanager = fake_flagmanager
check(flags.flag_versions('x.ms') == ['Original', 'edges'], 'flag_versions lists the saved names')
flags.save_flags('x.ms', 'edges')
check(versions == ['Original', 'edges'] and ('delete', 'edges') in calls,
      'save_flags replaces an existing version instead of leaving a .old copy')
flags.save_flags('x.ms', 'applycal')
check(('delete', 'applycal') not in calls and versions[-1] == 'applycal',
      'save_flags saves a new version without a delete')
try:
    flags.restore_flags('x.ms', 'postcal')
    check(False, 'restore_flags raises on a missing version')
except RuntimeError as e:
    check('postcal' in str(e), 'restore_flags raises on a missing version')
flags.restore_flags('x.ms', 'edges')
check(calls[-1] == ('restore', 'edges'), 'restore_flags restores an existing version')
from brightpipe.steps import flagging, bandpass as bp_step
check(flagging.FLAG_VERSION == 'tfcrop' and bp_step.FLAG_VERSION == 'edges',
      'solve steps start from tfcrop, applysplit from edges')

# --- a rerun from a step forgets the caltables and report stages of that step and later ones
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435O')
    os.makedirs(os.path.join(run, 'reports'))
    ctxf = PipelineContext.load(run)
    for name in ('accor', 'gcal', 'tsys', 'sbd', 'gff', 'bps', 'acscl'):
        ctxf.register(CalTable(f'cal/cal.{name}', 'nearest', [], name))
    rep = os.path.join(run, 'reports', 'flagreport.json')
    stages = ['tfcrop', 'apriori', 'fringefitting', 'bandpass', 'applycal', 'rflag']
    json.dump([{'stage': s, 'total': 0.1} for s in stages], open(rep, 'w'))
    from brightpipe import pipeline as _pipe
    _pipe.forget_products(ctxf, ['calibratorsearch', 'globalfringefit', 'bandpass', 'applysplit'])
    check([c.name for c in ctxf.caltables] == ['accor', 'gcal', 'tsys'],
          'forget_products drops sbd, gff, bps and acscl on a rerun from calibratorsearch')
    check([e['stage'] for e in json.load(open(rep))] == ['tfcrop', 'apriori'],
          'forget_products drops the later flag-report stages')
    from brightpipe.steps import calibratorsearch, globalfringefit, bandpass as _bp
    check(calibratorsearch.APPLIED == ('accor', 'gcal', 'tsys')
          and globalfringefit.APPLIED == ('accor', 'gcal', 'tsys', 'sbd')
          and _bp.APPLIED == ('accor', 'gcal', 'tsys', 'sbd', 'gff')
          and _bp.ACSCL_APPLIED == ('accor', 'bps'),
          'solve steps name the tables under their solves')

# --- importdata.check_fields works on a freshly loaded context (the schedule loads lazily)
from brightpipe import schedule as _sched
from brightpipe.steps import importdata as _imp
import contextlib as _ctxlib
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435O')
    os.makedirs(os.path.join(run, 'reports'))
    key = os.path.join(PKG_ROOT, 'tests', 'data', 'bb435o_mpc.key')
    fields = _sched.fields_from_key(key)
    json.dump({'key_file': 'bb435o_mpc.key', 'experiment': 'BB435O', 'fields': fields},
              open(os.path.join(run, 'reports', 'schedule.json'), 'w'))
    ctxi = PipelineContext.load(run)          # nothing in memory: prepwork did not run here
    check(ctxi.fields is None, 'fresh context has no schedule table in memory')

    class FakeMsmd:
        names = ['NRAO530', 'P211P00']
        def scannumbers(self): return [1, 2]
        def fieldsforscans(self, scans): return [0, 1]
        def namesforfields(self, ids): return [self.names[i] for i in ids]
        def phasecenter(self, i): return {'m0': 0.0, 'm1': 0.0}
    class FakeQuanta:
        def convert(self, q, unit): return {'value': 0.0}
    @_ctxlib.contextmanager
    def fake_open_msmd(vis):
        yield FakeMsmd()
    with _mock.patch.object(_imp.ms, 'open_msmd', fake_open_msmd), \
         _mock.patch.object(_imp.ctools, 'quanta', FakeQuanta, create=True):
        with _ctxlib.redirect_stdout(io.StringIO()):
            _imp.check_fields(ctxi, 'x.ms')
        check(True, 'check_fields passes on a loaded context when the schedule explains every field')
        FakeMsmd.names = ['NRAO530', 'BOGUS']
        try:
            with _ctxlib.redirect_stdout(io.StringIO()):
                _imp.check_fields(ctxi, 'x.ms')
            check(False, 'check_fields raises on an unexplained field')
        except RuntimeError as e:
            check('BOGUS' in str(e), 'check_fields raises on an unexplained field')

# --- imaging geometry (CASA-free)
from brightpipe.steps import imaging as _img
check(_img.box_halfwidth(-10.0) == 1.0 and abs(_img.box_halfwidth(-30.0) - 1.25) < 1e-9 and _img.box_halfwidth(-50.0) == 1.5,
      'box half-width: 1.0 arcsec north of -20, 1.5 south of -40, linear between')
import numpy as _np
yy, xx = _np.mgrid[-128:128, -128:128]
sig_x, sig_y = 3.0, 6.0                          # FWHM 7.06 px along x, 14.13 px along y
psf = _np.exp(-0.5 * ((xx / sig_x) ** 2 + (yy / sig_y) ** 2))
minor, major, pa = _img.beam_widths(psf, 1.0)
check(abs(minor - 7.06) < 0.25 and abs(major - 14.13) < 0.25 and pa == 0.0,
      f'beam_widths finds the minor and major FWHM and the major axis north-south: {minor:.2f} {major:.2f} {pa}')
psf_ew = _np.exp(-0.5 * ((xx / sig_y) ** 2 + (yy / sig_x) ** 2))
check(_img.beam_widths(psf_ew, 1.0)[2] == 90.0, 'beam_widths: an east-west major axis is position angle 90')
b = _np.array([1.0e6, 5.0e6]); w = _np.array([1.0, 1.0]); lam = 0.065
cell_between = lam / (2 * 3.0e6) * _img.MAS     # grid radius 3000 km: the 5000 km point falls off
check(abs(_img.offgrid_weight(b, w, lam, cell_between) - 0.5) < 1e-9, 'offgrid_weight counts the weight beyond the grid radius')
with tempfile.TemporaryDirectory() as tmp:
    prefix = os.path.join(tmp, 'P1')
    for ext in ('.fits', '_dirty.fits', '.png', '.fits.pybdsf.log', '.ms'):
        open(prefix + ext, 'w').close()
    sys.modules['casatasks'].rmtables = lambda paths: None
    _img.clear_products(prefix)
    check(not os.path.exists(prefix + '.fits') and not os.path.exists(prefix + '.png')
          and not os.path.exists(prefix + '.fits.pybdsf.log') and os.path.exists(prefix + '.ms'),
          'clear_products removes image products and the PyBDSF log, and leaves the split MS')
flagged = {'BR': 1.0, 'FD': 0.14, 'HN': 0.66, 'LA': 0.75, 'MK': 0.83, 'OV': 0.97}
check(_img.antennas_with_data(flagged, _img.MIN_ANTENNA_DATA) == 3 and _img.antennas_with_data(flagged, 0.0) == 5,
      'antennas_with_data: a quarter of the data unflagged counts, a sliver does not, an empty antenna never')
check(_img.usable_antennas(flagged) == 3 and _img.usable_antennas(flagged) < _img.MIN_ANTENNAS,
      'usable_antennas: three antennas with a quarter of their data are short of the four a split needs')
from brightpipe.steps import catalog as _cat
short = {'skipped': '3 usable antennas, 4 needed'}
twin = {'skipped': 'duplicate phase center of P1', 'duplicate_of': 'P1'}
check(_cat.unimaged_class({'lower': short, 'upper': short}) == _cat.NO_DATA
      and _cat.unimaged_class({'lower': short}) == _cat.NO_DATA
      and _cat.unimaged_class({'lower': twin, 'upper': twin}) == 'none',
      'a field with no image is no data when its subbands lacked antennas, and none when it is a duplicate phase center')
def _one(snr, other=None):
    bands = {'upper': {'snr': snr}}
    if other is not None:
        bands['lower'] = {'snr': other}
    return {'home': 'upper', 'bands': bands}
check(_cat.classify(_one(_cat.DETECT_SNR + 0.01)) == _cat.CANDIDATE
      and _cat.classify(_one(_cat.NOISE_CEILING_SNR + 0.01)) == _cat.SINGLE
      and _cat.classify(_one(_cat.DETECT_SNR - 0.01)) == 'none',
      'classify: one band at the threshold is a candidate up to the noise ceiling and a detection above it')
check(_cat.classify(_one(8.0, _cat.MATCH_SNR)) == _cat.DUAL and _cat.classify(_one(8.0, _cat.MATCH_SNR - 0.01)) == _cat.SINGLE
      and _cat.classify(_one(5.9, 7.0)) == 'none',
      'classify: dual-band needs the threshold in the home band and MATCH_SNR in the other inside its ellipse')

# --- association from catalog_fields.csv against a synthetic 4FGL table (CASA-free)
from brightpipe import association as _assoc
from astropy.table import Table as _Table
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435C')
    os.makedirs(os.path.join(run, 'catalog'))
    rows = [{'field': 'P173P00', 'candidate_id': 'C001', 'is_primary': True, 'class': _cat.SINGLE,
             'pc_ra': 205.5, 'pc_dec': 10.7, 'lower_peak': 3e-3, 'upper_peak': '', 'lower_peak_snr': 30.0,
             'upper_peak_snr': ''},
            {'field': 'P173P01', 'candidate_id': 'C002', 'is_primary': True, 'class': 'none',
             'pc_ra': 205.6, 'pc_dec': 10.7, 'lower_peak': '', 'upper_peak': '', 'lower_peak_snr': 3.0,
             'upper_peak_snr': 2.0}]
    import csv as _csv
    with open(os.path.join(run, 'catalog', 'catalog_fields.csv'), 'w', newline='') as f:
        w = _csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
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
          and abs(out[0]['lr'] - out[0]['position_term'] / out[0]['expected_chance']) < 0.02 * out[0]['lr'],
          'association scores only fields with a detection or candidate, by offset in position errors')
    check(os.path.exists(os.path.join(run, 'catalog', 'associations.csv')), 'associations.csv written')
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
    fields_csv = os.path.join(run, 'catalog', 'catalog_fields.csv')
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
          and os.path.exists(os.path.join(run, 'catalog', 'selection.csv')),
          'the Fermi sheet, the association sheet and selection.csv are written with the associations')
    # the step: the config's catalog, recorded by name and digest
    from brightpipe.steps import association as _assoc_step
    from brightpipe.config import Config as _StepConfig
    class _StepCtx:
        pass
    fake = _StepCtx()
    fake.workdir = run
    fake.config = _StepConfig(fermi_catalog=fermi)
    with contextlib.redirect_stdout(io.StringIO()):
        _assoc_step.run(fake)
    check(fake.association['fermi'] == 'fermi.fits' and len(fake.association['sha256']) == 64
          and fake.association['scored'] == 1 and fake.association['inside95'] == 1,
          'the association step uses config.fermi_catalog and records it by name and digest')
    check(len(_Table.read(_assoc.PACKAGED_FERMI, hdu=1)) == 6659 and len(_Table.read(_assoc.PACKAGED_SELECTION)) == 738
          and _StepConfig().steps[-1] == 'association',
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


# --- the shortlist over sessions: repeats, the cutoff, panels joined (CASA-free)
from brightpipe import shortlist as _short
def _scored(session, field, fermi, snr, lr):
    return {'session': session, 'field': field, 'fermi': fermi, 'snr': snr, 'lr': lr}
rows = [_scored('A', 'P001P00', 'F1', 9.0, 5.0), _scored('B', 'P001P00', 'F1', 12.0, 6.0),
        _scored('A', 'P001P01', 'F1', 7.0, 0.5), _scored('A', 'P002P00', 'F2', 8.0, 2.0),
        _scored('B', 'P003P00', 'F3', 6.5, None)]
_short.mark_repeats(rows)
check([r['repeat_of'] for r in rows] == ['B', '', '', '', ''],
      'a field in two sessions counts once, from the session with the higher SNR')
groups = _short.apply_cutoff(rows, 2.0)
check([r['passes'] for r in rows] == [False, True, False, True, False]
      and [r['rank_in_fermi'] for r in rows] == [None, 1, 2, 1, None] and sorted(groups) == ['F1', 'F2'],
      'a source passes at the cutoff or above; a repeat and an unscored source do not, and neither is ranked')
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
    for name, files in (('BB435B', ['state.json', 'catalog/catalog_fields.csv']), ('BB435A', ['state.json']),
                        ('notes', ['readme.txt'])):
        for rel in files:
            os.makedirs(os.path.dirname(os.path.join(tmp, name, rel)), exist_ok=True)
            open(os.path.join(tmp, name, rel), 'w').close()
    ready, waiting = _short.find_sessions(tmp)
    check(ready == [os.path.join(tmp, 'BB435B')] and waiting == ['BB435A'],
          'the shortlist reads the session folders that have a catalog and names those that do not yet')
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
full, half, hollow = [_sky.crowd_style({'inside': True}, kind) for kind in (_cat.DUAL, _cat.SINGLE, _cat.CANDIDATE)]
check(full['mfc'] == _sky.INSIDE and 'fillstyle' not in full and half['fillstyle'] == 'left'
      and half['markerfacecoloralt'] == 'white' and hollow['mfc'] == 'white' and hollow['mec'] == _sky.INSIDE
      and _sky.crowd_style({'inside': False}, _cat.DUAL)['marker'] == 's' and full['ms'] < _sky.center_style(
          {'inside': True, 'on_disk': True, 'class': _cat.DUAL})['ms'],
      'a crowded panel puts the class in the fill of a smaller marker: full, half, white')
check(_pages.sexagesimal(262.7464689276747, -11.365943677777777) == '17:30:59.1525 -11:21:57.397'
      and _pages.sexagesimal(14.99999999, 0.0) == '01:00:00.0000 +00:00:00.000',
      'sexagesimal writes a position in hours and degrees and carries a rounded 60 seconds over')
check(_pages.flux_text({'upper_flux': '0.0032', 'upper_flux_err': '-1.0'}, 'upper') == 'upper: under 3.20 mJy'
      and _pages.flux_text({'lower_flux': '', 'lower_flux_err': ''}, 'lower') == 'lower: no flux'
      and _pages.index_text({'alpha': '-0.38', 'alpha_err': '', 'alpha_note': '<'}) == 'spectral index: at most -0.38',
      'the shortlist pages write a limit as a limit')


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
ra, dec = sky.galactic_to_icrs(0.0, 0.0)
check(abs(ra - 266.405) < 0.01 and abs(dec + 28.936) < 0.01, 'galactic_to_icrs puts the Galactic center at 17h45.6m -28.94')
from brightpipe import layout as _layout
check(_layout.plot('tsys', 'apriorical') == os.path.join('plots', '05_tsys.png')
      and _layout.plot('fermi', 'association') == os.path.join('plots', '12_fermi.png'),
      'layout.plot numbers a plot by the step that first makes it')

# --- the two bands at the same position: a beam-shaped ellipse
low = {'beam': [2.0, 8.0, 0.0], 'peak_offset_mas': [0.0, 0.0]}            # major axis north-south
def _up(east, north):
    return {'beam': [1.0, 4.0, 0.0], 'peak_offset_mas': [east, north]}
check(_img.band_offset(low, _up(5.0, 20.0)) == (2.5, 2.5), 'band_offset: majors along and minors across the larger beam')
check(_img.same_position(low, _up(0.0, 20.0)) and _img.same_position(low, _up(5.0, 0.0)),
      'same_position: 2.5 majors along the beam or 2.5 minors across it is inside the ellipse')
check(not _img.same_position(low, _up(20.0, 0.0)) and not _img.same_position(low, _up(5.0, 20.0)),
      'same_position: 20 mas across the beam passed a circle of three majors and fails the ellipse')
east_west = {'beam': [2.0, 8.0, 90.0], 'peak_offset_mas': [0.0, 0.0]}
check(_img.same_position(east_west, _up(20.0, 0.0)), 'same_position follows the position angle of the beam')

# --- the look itself: a plane [x, y] with the phase center at pixel (20, 20), a north-south beam
import numpy as np
plane = np.zeros((41, 41))
plane[20, 26] = 5.0         # 6 mas north of the center: inside (3 majors of 8 mas along the beam)
plane[10, 20] = 9.0         # 10 mas east: outside (3 minors of 2 mas across it)
plane[20, 15] = -4.0        # 5 mas south: inside
peak_in, at_in, low_in = _img.ellipse_stats(plane, 1.0, (20, 20), (0.0, 0.0), [2.0, 8.0, 0.0])
check(peak_in == 5.0 and at_in == [20, 26] and low_in == -4.0,
      'ellipse_stats takes the brightest and the most negative pixel inside the match ellipse, not the brighter one beside it')
check(_img.ellipse_stats(plane, 1.0, (20, 20), (10.0, 0.0), [2.0, 8.0, 0.0])[0] == 9.0
      and _img.reference_band({'lower': {'peak_snr': 5.0}, 'upper': {'peak_snr': 7.0}, 'x': {'skipped': 'no'}}) == 'upper'
      and _img.reference_band({'lower': {'peak_snr': 5.0}, 'upper': {'peak_snr': 5.0}}) == 'lower',
      'the ellipse follows the position it is given, and the stronger band is the reference (the first on a tie)')

# --- the sources of a field: each band's detection, the other band inside its ellipse (the image reads are faked)
class _Ctx:
    session_code = 'BB435X'
    session_id = 'BB435X'
    def field_info(self, name):
        return {}
    def path(self, *parts):
        return '/'.join(parts)
def _band(subband, snr, east, north, freq, in_ellipse=None):
    """A split record; ``in_ellipse`` is the SNR its residual holds inside the other band's ellipse"""
    return {'subband': subband, 'peak_snr': snr, 'rms': 1e-4, 'peak': snr * 1e-4, 'beam': [2.0, 8.0, 0.0],
            'n_ant': 6, 'peak_pixel': [100, 100], 'peak_offset_mas': [east, north],
            'offset_mas': float(np.hypot(east, north)), 'freq': freq, 'ra': 270.0, 'dec': -25.0,
            'flux_model': snr * 1e-4, 'in_ellipse': in_ellipse}
looked = []
cleaned = []
def _fake_look(path, src, ref):
    looked.append((src['subband'], ref['subband']))
    return {'own': False, 'pixel': [60, 60], 'offset_mas': [ref['peak_offset_mas'][0] + 1.0, ref['peak_offset_mas'][1] + 2.0],
            'peak': src['in_ellipse'] * 1e-4, 'snr': src['in_ellipse'], 'neg_snr': 2.5}
def _fake_clean(ctx, field, subband, src, dirty, pixel):
    cleaned.append((subband, pixel))
    return {'cleaned': True, 'clean_ok': True, 'flux_model': 7e-4}
real_look, real_clean = _img.look_in_ellipse, _img.clean_split
_img.look_in_ellipse, _img.clean_split = _fake_look, _fake_clean
def _sources(lower, upper):
    del looked[:], cleaned[:]
    subbands = {'lower': lower, 'upper': upper}
    found = _img.find_sources(_Ctx(), 'P1', subbands, {'lower': None, 'upper': None})
    for source in found:                      # what finish_split copies for a band's own peak
        for name, seen in source['bands'].items():
            if seen['own']:
                seen['flux_model'] = subbands[name]['flux_model']
    return subbands, found
def _component(east, north, flux):
    """A fitted component at an offset (mas) to the test phase center"""
    ra, dec = _cat.peak_position({'ra': 270.0, 'dec': -25.0}, [east, north])
    return {'ra': ra, 'dec': dec, 'total': flux, 'total_err': 1e-4, 'fit_peak': flux, 'fitted_at': 'peak'}
# the fit box is wider than the beam: a brighter component 14 mas up the beam is something else
fitted = {'upper': [_component(1.0, 12.5, 6e-4), _component(1.0, 26.0, 9e-4)]}

subbands, found = _sources(_band('lower', 8.0, 0.0, 0.0, 4.9e9), _band('upper', 6.5, 1.0, 12.0, 7.6e9))
near = _cat.field_rows_for(_Ctx(), 'P1', subbands, found, fitted)
check(len(found) == 1 and found[0]['home'] == 'lower' and found[0]['bands']['upper']['own'] and looked == [],
      'find_sources: two detections inside each other\'s ellipse are one source, the stronger band its home')
check(len(near) == 1 and near[0]['class'] == _cat.DUAL and near[0]['source'] == 1 and near[0]['upper_flux'] == 6e-4
      and near[0]['sep_majors'] == 1.5 and near[0]['match_snr'] == 6.5,
      'field_rows_for: a band a tooth along the beam is the same source and keeps the flux fitted at its pixel')

subbands, found = _sources(_band('lower', 8.0, 0.0, 0.0, 4.9e9), _band('upper', 5.5, 300.0, 100.0, 7.6e9, in_ellipse=3.2))
apart = _cat.field_rows_for(_Ctx(), 'P1', subbands, found, fitted)[0]
check(looked == [('upper', 'lower')] and cleaned == [] and apart['class'] == _cat.SINGLE
      and abs(apart['upper_flux'] - _cat.LIMIT_SIGMA * 1e-4) < 1e-12 and apart['upper_flux_err'] == -1.0
      and apart['alpha_note'] == '<' and apart['upper_peak_snr'] == 3.2
      and 'upper: under 6 sigma inside the ellipse' in apart['note'],
      'a band with nothing counted inside the ellipse gives a limit, not the flux of an unrelated peak')

# the case the search was built for: each band's brightest pixel is a detection, 60 mas apart
subbands, found = _sources(_band('lower', 14.0, 0.0, 0.0, 4.9e9, in_ellipse=3.0),
                           _band('upper', 9.0, 60.0, 0.0, 7.6e9, in_ellipse=6.4))
two = _cat.field_rows_for(_Ctx(), 'P1', subbands, found, {})
check(len(found) == 2 and [f['home'] for f in found] == ['lower', 'upper']
      and looked == [('upper', 'lower'), ('lower', 'upper')] and cleaned == [('upper', [60, 60])],
      'find_sources: two detections apart are two sources, each looked for in the other band; what counts is cleaned')
check([r['source'] for r in two] == [1, 2] and two[0]['class'] == _cat.DUAL and two[0]['upper_peak_snr'] == 6.4
      and two[0]['upper_flux'] == 7e-4 and two[1]['class'] == _cat.SINGLE and two[1]['home'] == 'upper'
      and two[1]['lower_peak_snr'] == 3.0 and two[1]['lower_flux_err'] == -1.0
      and 'one of 2 sources in this field' in two[1]['note'] and two[0]['ra'] != two[1]['ra'],
      'field_rows_for: a row per source, each with its own class, position and what the other band has there')
check(_cat.field_classes(two) == {'P1': _cat.DUAL}, 'a field with two sources carries the better class')

subbands, found = _sources(_band('lower', 4.8, 0.0, 0.0, 4.9e9), _band('upper', 4.6, 300.0, 100.0, 7.6e9, in_ellipse=2.9))
noise = _cat.field_rows_for(_Ctx(), 'P1', subbands, found, {})[0]
check(len(found) == 1 and found[0]['home'] == 'lower' and noise['class'] == 'none' and noise['match_snr'] == 2.9
      and noise['ra'] is None and _cat.ellipse_control([noise, near[0]]) == {'snr': 2.9, 'field': 'P1', 'fields': 1},
      'a field without a detection gets the same look around its brightest noise peak: the chance rate')
bare = _cat.field_rows_for(_Ctx(), 'P1', {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': dict(short, ra=270.0, dec=-25.0)}, [], {})
check(len(bare) == 1 and bare[0]['class'] == _cat.NO_DATA and '3 usable antennas' in bare[0]['note'],
      'a field with no image keeps one row')
_img.look_in_ellipse, _img.clean_split = real_look, real_clean

print('\nALL CHECKS PASSED')
