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
    ctx.session_ms = 'work/obs.ms'
    ctx.register(CalTable('work/calibration/cal.acc', 'nearest', [], 'accor'))
    ctx.register(CalTable('work/calibration/cal.sbd', 'nearest', [], 'sbd'))
    ctx.refant = 'PT'
    ctx.mark_complete('prepwork')
    ctx.sources = {'P173P00': {'lower': {'fits': 'results/P173P00/lower/P173P00.fits'}}}
    ctx.save()

    state = json.load(open(os.path.join(run, 'state.json')))
    check(state['state']['session_ms'] == 'work/obs.ms', 'state.json keeps session_ms relative')
    check(state['caltables'][0]['table'] == 'work/calibration/cal.acc', 'state.json keeps caltable paths relative')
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
    check(ctx2.ms == os.path.join(run, 'work/obs.ms'), 'ctx.ms resolves against workdir, not cwd')
    args = ctx2.apply_args()
    check(args['gaintable'] == [os.path.join(run, 'work/calibration/cal.acc'),
                                os.path.join(run, 'work/calibration/cal.sbd')],
          'apply_args resolves caltables to absolute paths in order')
    check(args['interp'] == ['nearest', 'nearest'] and args['spwmap'] == [[], []], 'apply_args interp/spwmap preserved')
    check(ctx2.apply_args(include=('accor',))['gaintable'] == [os.path.join(run, 'work/calibration/cal.acc')], 'apply_args include picks the named tables')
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

    # --- legacy state.json with a full config snapshot loads quietly
    st = json.load(open(os.path.join(run, 'state.json')))
    st['config'] = d   # old format: whole config dict
    json.dump(st, open(os.path.join(run, 'state.json'), 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PipelineContext.load(run).save()
    check('changed' not in buf.getvalue(), 'legacy full-snapshot state.json loads without a false warning')
    check('sha256' in json.load(open(os.path.join(run, 'state.json')))['config'], 'legacy snapshot replaced by digest on next save')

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
check(gff.GFF_INTERP == 'nearest', 'GFF is applied with nearest interpolation')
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
        ctxf.register(CalTable(f'work/calibration/cal.{name}', 'nearest', [], name))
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
          and _bp.ACSCL_APPLIED == ('accor', 'sbd', 'gff', 'bps'),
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
minor, major, pa = _img.lobe_widths(psf, 1.0)
check(abs(minor - 7.06) < 0.25 and abs(major - 14.13) < 0.25 and pa == 0.0,
      f'lobe_widths finds the minor and major FWHM and the major axis north-south: {minor:.2f} {major:.2f} {pa}')
psf_ew = _np.exp(-0.5 * ((xx / sig_y) ** 2 + (yy / sig_x) ** 2))
check(_img.lobe_widths(psf_ew, 1.0)[2] == 90.0, 'lobe_widths: an east-west major axis is position angle 90')
b = _np.array([1.0e6, 5.0e6]); w = _np.array([1.0, 1.0]); lam = 0.065
cell_between = lam / (2 * 3.0e6) * _img.MAS     # grid radius 3000 km: the 5000 km point falls off
check(abs(_img.offgrid_weight(b, w, lam, cell_between) - 0.5) < 1e-9, 'offgrid_weight counts the weight beyond the grid radius')
with tempfile.TemporaryDirectory() as tmp:
    prefix = os.path.join(tmp, 'P1')
    for ext in ('.fits', '_dirty.fits', '.png', '.ms'):
        open(prefix + ext, 'w').close()
    sys.modules['casatasks'].rmtables = lambda paths: None
    _img.clear_products(prefix)
    check(not os.path.exists(prefix + '.fits') and not os.path.exists(prefix + '.png') and os.path.exists(prefix + '.ms'),
          'clear_products removes image products and leaves the split MS')

# --- association from catalog_fields.csv against a synthetic 4FGL table (CASA-free)
from brightpipe import association as _assoc
from astropy.table import Table as _Table
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435C')
    os.makedirs(os.path.join(run, 'catalog'))
    rows = [{'field': 'P173P00', 'candidate_id': 'C001', 'is_primary': True, 'class': 'detected',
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
                'Conf_68_SemiMajor': [0.05], 'Conf_68_SemiMinor': [0.04], 'Conf_68_PosAng': [30.0]})
    t['RAJ2000'].unit = 'deg'; t['DEJ2000'].unit = 'deg'
    fermi = os.path.join(tmp, 'fermi.fits'); t.write(fermi)
    with contextlib.redirect_stdout(io.StringIO()):
        out = _assoc.main([run, fermi])
    check(len(out) == 1 and out[0]['field'] == 'P173P00' and out[0]['lr'] > 5 and out[0]['passes'],
          'association scores only detected or marginal fields and keeps the LR form')
    check(os.path.exists(os.path.join(run, 'catalog', 'associations.csv')), 'associations.csv written')

print('\nALL CHECKS PASSED')
