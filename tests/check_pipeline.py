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
from brightpipe.config import ALL_STEPS
for name in ALL_STEPS:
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
    check(ctx.config.manual_flags == [] and ctx.config.refant is None, 'the defaults hold no session decision')
    check('steps' not in json.load(open(os.path.join(run, 'config.json'))), 'config.json holds session decisions only, no list of steps')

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
    check(state['config_used']['file'] == 'config.json' and state['config_used']['sha256'] == ctx.config.digest()
          and state['config_used']['values'] == ctx.config.to_dict(),
          'state.json carries the config digest and values')
    check(len(state['config_used']['sha256']) == 64, 'digest is a full sha256 hex')

    # --- digest ignores formatting, tracks values
    cfg_path = os.path.join(run, 'config.json')
    d0 = ctx.config.digest()
    raw = json.load(open(cfg_path))
    json.dump(dict(reversed(list(raw.items()))), open(cfg_path, 'w'), indent=8)   # reorder + reindent
    from brightpipe.config import Config as _C
    check(_C.load(cfg_path).digest() == d0, 'digest unchanged by key order / whitespace')
    raw2 = dict(raw); raw2['refant'] = 'LA'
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

    # prepwork has run here and flagging has not: a key of each is changed
    d = json.load(open(cfg_path)); d['tsys_missing_ok'] = ['SC']; d['manual_flags'] = ["mode='manual' antenna='BR'"]
    json.dump(d, open(cfg_path, 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ctx3 = PipelineContext.load(run)
    check('config.json changed after the steps that use it ran' in buf.getvalue(), 'drift warning fires on a value change')
    check('tsys_missing_ok' in buf.getvalue() and '-f prepwork' in buf.getvalue() and 'manual_flags' not in buf.getvalue(),
          'the warning names the key whose step has run and the step to rerun from; a key whose step has not run is just taken up')
    check(ctx3.config.tsys_missing_ok == ['SC'], 'live config.json is what the steps get')
    ctx3.save()
    kept = json.load(open(os.path.join(run, 'state.json')))['config_used']['values']
    check(kept['tsys_missing_ok'] == [] and kept['manual_flags'] == ["mode='manual' antenna='BR'"],
          'state.json keeps the value the completed step ran under, and takes up the other key')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ctx3 = PipelineContext.load(run)
    check('tsys_missing_ok' in buf.getvalue(), 'a save does not clear the warning: it stays until the step has rerun')
    from brightpipe import summary as _summ
    check(any('tsys_missing_ok' in line and '-f prepwork' in line for line in _summ.header(ctx3)),
          'the summary carries the same warning')
    ctx3.mark_complete('prepwork')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PipelineContext.load(run)
    check('changed' not in buf.getvalue(), 'once the step has rerun the new value is the applied one and the warning is gone')

    # --- restart_from marks a step and everything after it incomplete, keeps the rest
    from brightpipe import pipeline as _pipe
    from brightpipe.summary import header as _summ_header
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

    # --- a --fields run is a trial: the steps that work field by field run but stay open, and a plain run closes them
    state_path = os.path.join(run, 'state.json')
    sched_path = os.path.join(run, 'reports', 'schedule.json')
    os.makedirs(os.path.dirname(sched_path), exist_ok=True)
    json.dump({'key_file': 'x_mpc.key', 'fields': {'P1p00': {'role': 'science'}}}, open(sched_path, 'w'))
    ran = []
    def _fake_step(name):
        return _mock.Mock(run=lambda c: ran.append(name.split('.')[-1]), REQUIRES=(), CALTABLES=(), FLAG_STAGES=())
    with _mock.patch.object(_pipe.importlib, 'import_module', side_effect=_fake_step):
        with contextlib.redirect_stdout(io.StringIO()):
            trial = _pipe.main(run, restart_from='imaging', fields=['p1p00'])
        st = json.load(open(state_path))
        check(ran == ['imaging', 'catalog', 'association'] and st['status']['applysplit']
              and not st['status'].get('imaging') and not st['status'].get('catalog')
              and st['state']['field_subset'] == ['P1P00'] and trial.wanted('P1p00') and not trial.wanted('P2P00'),
              'a --fields run does its steps for the named fields, under the names the MS has, and leaves them not complete')
        check(any('Field subset run' in line for line in _summ_header(trial)), 'the summary says the last run was a field subset run')
        del ran[:]
        with contextlib.redirect_stdout(io.StringIO()):
            _pipe.main(run)
        st = json.load(open(state_path))
        check(ran == ['imaging', 'catalog', 'association'] and st['status']['imaging'] and st['status']['association']
              and st['state']['field_subset'] is None,
              'the next run without --fields does those steps for every field and marks them complete')
        del ran[:]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _pipe.main(run, fields=['P1P00'])
        check(ran == [] and '--fields changed nothing' in buf.getvalue()
              and json.load(open(state_path))['state']['field_subset'] is None,
              '--fields on a complete session without -f runs nothing, says so, and records no subset')
        try:
            _pipe.main(run, restart_from='imaging', fields=['P9P99']); check(False, '--fields refuses an unknown field')
        except ValueError as e:
            check('P9P99' in str(e) and json.load(open(state_path))['status']['imaging'],
                  '--fields refuses a name the session does not have, before anything is forgotten')
    os.remove(sched_path)
    # preconditions: apriorical without flagging is refused, nothing runs
    ctxp = PipelineContext.load(run); ctxp.status = {'prepwork': True, 'importdata': True, 'fixgains': True}; ctxp.save()
    _pipe.ALL_STEPS = ['prepwork', 'importdata', 'fixgains', 'apriorical']     # a list with flagging missing, on purpose
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _pipe.main(run, restart_from='apriorical')
        check(False, 'precondition enforced')
    except RuntimeError as e:
        check("'flagging'" in str(e) and 'apriorical' in str(e), 'main refuses a step whose REQUIRES are incomplete, naming them')
    _pipe.ALL_STEPS = ALL_STEPS
    from brightpipe.steps import apriorical as _ap, prepwork as _pw
    check(_ap.REQUIRES == ('fixgains', 'flagging') and _pw.REQUIRES == (), 'REQUIRES tuples present')

    # --- restart keeps config, drops state
    ctx4 = PipelineContext.load(run, restart=True)
    check(ctx4.config.tsys_missing_ok == ['SC'] and not ctx4.status, 'restart keeps config, drops status')

    # --- the steps are a constant of the code; a list in an older config.json is said to be unread, and dropped
    check(ALL_STEPS.index('fixgains') == ALL_STEPS.index('importdata') + 1, 'fixgains runs right after importdata')
    d['steps'] = ['prepwork', 'importdata']
    json.dump(d, open(cfg_path, 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        short = PipelineContext.load(run)
    check('no longer read' in buf.getvalue() and 'steps' not in short.config.to_dict(),
          'an older config.json with a shorter list of steps loads; the list is not read, and the run says so')
    d['steps'] = list(ALL_STEPS)
    json.dump(d, open(cfg_path, 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        PipelineContext.load(run)
    check('no longer read' not in buf.getvalue(), 'the full list in an older config.json is passed over in silence')
    del d['steps']; json.dump(d, open(cfg_path, 'w'))
    # --- unknown key in config.json is an error (typo protection)
    d['tsys_clipp'] = [0, 1000]
    json.dump(d, open(cfg_path, 'w'))
    try:
        PipelineContext.load(run); check(False, 'unknown config key rejected')
    except KeyError as e:
        check('tsys_clipp' in str(e), 'unknown config key rejected with its name')
    del d['tsys_clipp']; json.dump(d, open(cfg_path, 'w'))

    # --- a key that became a constant: an older config.json and state.json still load, without a drift warning
    ctxr = PipelineContext.load(run); ctxr.save()
    d['subbands'] = {'lower': '0~3', 'upper': '4~7'}
    json.dump(d, open(cfg_path, 'w'))
    old_state = json.load(open(os.path.join(run, 'state.json')))
    old_state['config'] = old_state.pop('config_used')       # the block's name until 2026-12-10
    old_state['config']['values']['subbands'] = {'lower': '0~3', 'upper': '4~7'}
    old_state['config']['values']['steps'] = list(ALL_STEPS)
    old_state['config']['sha256'] = '0' * 64
    json.dump(old_state, open(os.path.join(run, 'state.json'), 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ctxr = PipelineContext.load(run)
    check('changed' not in buf.getvalue() and 'subbands' not in ctxr.config.to_dict(),
          'a retired config key at its old value is dropped, and is no config change')
    d['subbands'] = {'lower': '0~1', 'upper': '2~7'}
    json.dump(d, open(cfg_path, 'w'))
    try:
        PipelineContext.load(run); check(False, 'a retired config key with another value is refused')
    except ValueError as e:
        check('subbands' in str(e), 'a retired config key with another value is refused')
    del d['subbands']; json.dump(d, open(cfg_path, 'w'))
    ctxr.save()

    # --- the session's name: the code from the data, the directory name before prepwork
    check(ctxr.session_name == os.path.basename(run), 'the session is named after its directory before prepwork')
    ctxr.session_code = 'BB435C'
    check(ctxr.session_name == 'BB435C', 'and by the code from the data after it')

    # --- a new session directory gets the defaults
    run3 = os.path.join(tmp, 'BB435E'); os.makedirs(run3)
    ctx6 = PipelineContext.load(run3)
    check(ctx6.config.tsys_missing_ok == [] and os.path.exists(os.path.join(run3, 'config.json')),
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
    return {'via': 'joint', 'snr': snr, 'home': 'upper', 'bands': bands}
check(_cat.DETECT_SNR < _cat.NOISE_CEILING_SNR and _cat.classify(_one(_cat.DETECT_SNR + 0.01)) == _cat.CANDIDATE
      and _cat.classify(_one(_cat.NOISE_CEILING_SNR + 0.01)) == _cat.SINGLE
      and _cat.classify(_one(_cat.DETECT_SNR - 0.01)) == 'none',
      'classify: a source at the threshold is a candidate up to the noise ceiling and a detection above it')
check(_cat.classify(_one(8.0, _cat.BAND_SNR)) == _cat.DUAL and _cat.classify(_one(8.0, _cat.BAND_SNR - 0.01)) == _cat.SINGLE
      and _cat.classify(_one(5.9, 7.0)) == 'none',
      'classify: dual-band needs the threshold in the image the source was found in and BAND_SNR in the other band at its pixel')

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
    _tables.write(fields_path, _cat.FIELD_TABLE, rows)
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
full, half, hollow = _mark(_cat.DUAL), _mark(_cat.SINGLE), _mark(_cat.CANDIDATE)
check(full['mfc'] == _sky.INSIDE and 'fillstyle' not in full and half['fillstyle'] == 'left'
      and half['markerfacecoloralt'] == 'white' and hollow['mfc'] == 'white' and hollow['mec'] == _sky.INSIDE
      and full['ms'] == half['ms'] == hollow['ms'] == _sky.FOUND_PT,
      'a found source carries its class in the fill of its marker: full, half, white')
check(_mark(_cat.DUAL, inside=False)['marker'] == 's' and _mark(_cat.DUAL, inside=False)['mfc'] == _sky.OUTSIDE
      and _mark(_cat.DUAL, faded=True)['mfc'] == _sky.FADED and _mark(_cat.SINGLE, faded=True)['mec'] == _sky.FADED,
      'the color says where a source lies: blue inside its ellipse, orange outside, gray under a cutoff')
check(_mark('none')['ms'] == _sky.QUIET_PT and _mark('none')['mfc'] == _sky.INSIDE and _mark('no data')['mfc'] == 'white'
      and _mark('none', on_disk=False)['mfc'] == 'white' and _mark(_cat.DUAL, size=_sky.CROWD_PT)['ms'] == _sky.CROWD_PT
      and _sky.center_style({'inside': True, 'on_disk': True, 'class': 'none'}, _cat.SINGLE)['fillstyle'] == 'left',
      'a center with nothing found is small, white when it has no image; a source takes its own class over its center\'s')
check(_pages.sexagesimal(262.7464689276747, -11.365943677777777) == '17:30:59.1525 -11:21:57.397'
      and _pages.sexagesimal(14.99999999, 0.0) == '01:00:00.0000 +00:00:00.000',
      'sexagesimal writes a position in hours and degrees and carries a rounded 60 seconds over')
check(_pages.flux_text({'upper_flux': 0.0032, 'upper_flux_err': None, 'upper_is_limit': True}, 'upper') == 'upper: under 3.20 mJy'
      and _pages.flux_text({'lower_flux': None, 'lower_flux_err': None, 'lower_is_limit': None}, 'lower') == 'lower: no flux'
      and _pages.flux_text({'lower_flux': 0.002, 'lower_flux_err': 0.0003, 'lower_is_limit': False}, 'lower') == 'lower: 2.00 ± 0.30 mJy'
      and _pages.index_text({'alpha': '-0.38', 'alpha_err': '', 'alpha_note': '<'}) == 'spectral index: at most -0.38',
      'the shortlist pages write a limit as a limit')
long_note = 'upper: 3 usable antennas, 4 needed; ' + 'a part of the note that runs on well past the width beside the images'
wrapped = _pages.note_lines(long_note)
longest = 0
for line in wrapped:
    longest = max(longest, len(line))
check(wrapped[0] == 'upper: 3 usable antennas, 4 needed' and len(wrapped) == 3 and longest <= _pages.NOTE_CHARS
      and len(_pages.note_lines('; '.join(['one part'] * 9))) == _pages.NOTE_LINES,
      'a note on a shortlist page starts a line per part, wraps a long part and stops at NOTE_LINES')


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
_, _, _, _below = sky.terms_panel(_ax, _items, cutoff=1.0)
_low = _ax.get_ylim()[0]
_, _, _, _all = sky.terms_panel(_fig.add_subplot(), _items)
_plt.close(_fig)
check(abs(_low - 0.02 / sky.CUTOFF_ROOM) < 1e-12 and _below == 1 and _all == 0,
      'the terms panel ends a set factor under the lowest term that passes; a source further down is counted, not drawn in place')
ra, dec = sky.galactic_to_icrs(0.0, 0.0)
check(abs(ra - 266.405) < 0.01 and abs(dec + 28.936) < 0.01, 'galactic_to_icrs puts the Galactic center at 17h45.6m -28.94')
from brightpipe import layout as _layout
check(_layout.plot('tsys', 'apriorical') == os.path.join('plots', '05_tsys.png')
      and _layout.plot('fermi', 'association') == os.path.join('plots', '12_fermi.png'),
      'layout.plot numbers a plot by the step that first makes it')

# --- how far apart two bands put their brightest pixel, in axes of the larger beam
low = {'beam': [2.0, 8.0, 0.0], 'peak_offset_mas': [0.0, 0.0]}            # major axis north-south
def _up(east, north):
    return {'beam': [1.0, 4.0, 0.0], 'peak_offset_mas': [east, north]}
check(_img.band_offset(low, _up(5.0, 20.0)) == (2.5, 2.5), 'band_offset: majors along and minors across the larger beam')

# --- the source of a field: the brightest pixel of the joint image, each band read there (the image reads are faked)
import numpy as np
class _Ctx:
    session_name = 'BB435X'
    def field_info(self, name):
        return {}
    def path(self, *parts):
        return '/'.join(parts)
elsewhere = {}          # (subband, x, y): what a band's dirty image holds at a pixel that is not its brightest
def _band(subband, snr, east, north, freq, pixel=(100, 100), at=None):
    """A split record with its brightest pixel at ``pixel``; ``at`` = {(x, y): snr} is what its
    dirty image holds at other pixels"""
    for (x, y), value in (at or {}).items():
        elsewhere[(subband, x, y)] = value * 1e-4
    return {'subband': subband, 'peak_snr': snr, 'rms': 1e-4, 'peak': snr * 1e-4, 'beam': [2.0, 8.0, 0.0],
            'n_ant': 6, 'peak_pixel': list(pixel), 'peak_offset_mas': [east, north], 'path': f'splits/P1_{subband}.ms',
            'offset_mas': float(np.hypot(east, north)), 'freq': freq, 'ra': 270.0, 'dec': -25.0}
def _joint(snr, pixel=(100, 100), east=0.0, north=0.0):
    return {'bands': ['lower', 'upper'], 'rms': 7e-5, 'peak': snr * 7e-5, 'snr': snr, 'neg_snr': 4.4,
            'pixel': list(pixel), 'offset_mas': [east, north], 'beam': [1.0, 4.0, 10.0], 'psf_sidelobe': 0.4,
            'cell': 1.0, 'imsize': 200}
cleaned = []
def _fake_pixel(path, x, y):
    subband = os.path.basename(path).split('_')[1].split('.')[0]
    return elsewhere[(subband, x, y)]
def _fake_clean(subband, src, pixel):
    cleaned.append((subband, pixel))
    flux = src['peak'] if pixel == src['peak_pixel'] else 7e-4
    return {'cleaned': True, 'clean_ok': True, 'flux_model': flux, 'clean_pixel': pixel}
fits = []               # every fit asked for: (split, flux, east, north, free)
fit_mode = ['good']     # what the stand-in for the visibility fit does: good, wanders or fails
def _fake_fit(vis, flux, east, north, free=True):
    fits.append((os.path.basename(vis), flux, east, north, free))
    if fit_mode[0] == 'fails':
        return None
    if fit_mode[0] == 'wanders' and free:
        return flux * 2, east + 30.0, north
    if free:
        return flux, east + 0.2, north - 0.1
    return flux * 0.9, east, north
real_fit = _cat.uvfit.fit_point
_cat.uvfit.fit_point = _fake_fit
real_pixel = _img.pixel_value
_img.pixel_value = _fake_pixel
def _field(lower, upper, joint):
    """find_source, and the one clean of each band that run() makes after it"""
    del cleaned[:]
    del fits[:]
    subbands = {'lower': lower, 'upper': upper}
    source = _img.find_source(_Ctx(), 'P1', subbands, joint)
    for name, src in subbands.items():
        pixel = _img.where_to_clean(src, source, name)
        if pixel is not None:
            src.update(_fake_clean(name, src, pixel))
    return subbands, source
# both bands peak where the joint image does
subbands, found = _field(_band('lower', 8.0, 0.0, 0.0, 4.9e9), _band('upper', 6.5, 0.0, 0.0, 7.6e9), _joint(10.0))
near = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['via'] == 'joint' and found['snr'] == 10.0 and found['home'] == 'lower'
      and cleaned == [('lower', [100, 100]), ('upper', [100, 100])],
      'find_source: the brightest pixel of the joint image is the source, the stronger band there its home, both cleaned there')
check(near['class'] == _cat.DUAL and abs(near['upper_flux'] - 6.5e-4) < 1e-12 and near['upper_flux_err'] == 1e-4 and near['found_in'] == 'joint' and near['joint_snr'] == 10.0
      and near['upper_peak_fraction'] == 1.0 and near['upper_is_lower_limit'] is False and near['beam_pa'] == 10.0
      and 'brightest pixel of its box' not in near['note'] and 'match_snr' not in _cat.FIELD_COLUMNS
      and near['upper_fit_east_mas'] == 0.2 and near['upper_fit_north_mas'] == -0.1
      and [f[0] for f in fits] == ['P1_lower.ms', 'P1_upper.ms'] and abs(fits[1][1] - 6.5e-4) < 1e-12 and fits[1][4] is True,
      'field_row_for: a dual-band row from the joint record, the flux a free fit to the visibilities started at the source')

# one source on two sidelobes (P189P00 in BB435A): the upper band's brightest pixel 60 mas off, 6.4 sigma at the source
subbands, found = _field(_band('lower', 14.0, 0.0, 0.0, 4.9e9),
                         _band('upper', 9.0, 60.0, 0.0, 7.6e9, pixel=(40, 100), at={(100, 100): 6.4}), _joint(15.0))
one = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['home'] == 'lower' and cleaned == [('lower', [100, 100]), ('upper', [100, 100])]
      and abs(found['bands']['upper']['own_fraction'] - 6.4 / 9.0) < 1e-9,
      'find_source: a band is read and cleaned at the joint pixel, not at its own brightest pixel on a sidelobe')
check(one['class'] == _cat.DUAL and one['upper_detect_snr'] == 6.4 and abs(one['upper_flux'] - 6.4e-4) < 1e-12
      and one['upper_is_lower_limit'] is True and one['lower_is_lower_limit'] is False and one['upper_is_limit'] is False
      and one['alpha'] is None and one['alpha_note'] == 'withheld' and one['upper_peak_fraction'] == 0.71
      and 'upper: the brightest pixel of its box, 9.0 sigma, is 60 mas from the source' in one['note']
      and 'its flux is a lower limit' in one['note'] and _cat.field_classes([one]) == {'P1': _cat.DUAL},
      'a counted band under OWN_PEAK_FRACTION of its own peak keeps its flux as a lower limit, and no index is given')
subbands, found = _field(_band('lower', 14.0, 0.0, 0.0, 4.9e9),
                         _band('upper', 9.0, 60.0, 0.0, 7.6e9, pixel=(40, 100), at={(100, 100): 7.5}), _joint(15.0))
kept = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(kept['upper_is_lower_limit'] is False and kept['alpha'] is not None and kept['alpha_note'] == '',
      'at or above OWN_PEAK_FRACTION the flux stands and the index is given')

fit_mode[0] = 'wanders'
held = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(abs(held['upper_flux'] - 0.9 * 7.5e-4) < 1e-12 and held['upper_fit_east_mas'] is None and held['upper_is_limit'] is False
      and 'upper: the free fit ended 30.0 mas from the source, position held' in held['note'],
      'a free fit that leaves its peak is made again with the position held, and the row says so')
fit_mode[0] = 'fails'
empty = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(empty['class'] == _cat.DUAL and empty['upper_is_limit'] is True and 'upper: no fit at the source' in empty['note'],
      'a counted band whose fit fails both ways gives a limit and says so')
fit_mode[0] = 'good'

# the other band has nothing at the source and a peak elsewhere: a limit, and not a second source
subbands, found = _field(_band('lower', 14.0, 0.0, 0.0, 4.9e9),
                         _band('upper', 9.0, 600.0, 0.0, 7.6e9, pixel=(10, 100), at={(100, 100): 3.2}), _joint(12.0))
far = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(far['class'] == _cat.SINGLE and ('upper', [10, 100]) in cleaned and far['upper_is_limit'] is True
      and abs(far['upper_flux'] - _cat.LIMIT_SIGMA * 1e-4) < 1e-12 and far['upper_flux_err'] is None
      and far['lower_is_limit'] is False and far['alpha_note'] == '<' and far['upper_detect_snr'] == 3.2
      and far['upper_is_lower_limit'] is False
      and 'is 600 mas from the source' in far['note'] and 'upper: 6 sigma limit' in far['note'],
      'a band under BAND_SNR at the source gives a limit, not the flux of the unrelated peak it was cleaned at')

# the joint image under the threshold, one band over it in its own image: the source of that band, as before
subbands, found = _field(_band('lower', 6.8, 20.0, 30.0, 4.9e9, pixel=(80, 130), at={(100, 100): 3.0}),
                         _band('upper', 4.0, 0.0, 0.0, 7.6e9, at={(80, 130): 2.0}), _joint(5.5))
alone = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['via'] == 'band' and found['home'] == 'lower' and found['snr'] == 6.8
      and found['bands']['upper']['pixel'] == [80, 130] and cleaned == [('lower', [80, 130])],
      'find_source: under the threshold in the joint image, a band at the threshold in its own image is the source')
check(alone['class'] == _cat.SINGLE and alone['found_in'] == 'lower' and alone['offset_mas'] == round(float(np.hypot(20.0, 30.0)), 2)
      and alone['joint_snr'] == 5.5 and alone['upper_is_limit'] is True and alone['beam_pa'] == 0.0,
      'field_row_for: a source found in one band sits at that band\'s brightest pixel and says which band')

# nothing anywhere: the record sits on the brightest pixel of the joint image, the control
subbands, found = _field(_band('lower', 4.8, 300.0, 100.0, 4.9e9, pixel=(20, 20), at={(100, 100): 3.9}),
                         _band('upper', 4.6, 0.0, 200.0, 7.6e9, pixel=(100, 180), at={(100, 100): 2.9}), _joint(5.2))
noise = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['via'] == 'joint' and cleaned == [] and noise['class'] == 'none' and noise['upper_detect_snr'] == 2.9
      and noise['ra'] is None and noise['found_in'] is None
      and _cat.band_control([noise, near]) == {'snr': 2.9, 'field': 'P1', 'fields': 1},
      'a field without a detection is read at the brightest pixel of its joint image: the chance rate of a band counting')
check(noise['lower_is_limit'] is True and noise['upper_is_limit'] is True and noise['lower_flux_err'] is None
      and abs(noise['lower_flux'] - _cat.LIMIT_SIGMA * 1e-4) < 1e-12 and noise['lower_snr'] is None and noise['alpha'] is None
      and noise['lower_is_lower_limit'] is None,
      'a field with nothing found carries a limit in each imaged band, not a flux')

# one band imaged: no joint image, the band's own brightest pixel decides
lone = {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': _band('upper', 7.0, 5.0, 5.0, 7.6e9)}
source = _img.find_source(_Ctx(), 'P1', lone, None)
single = _cat.field_row_for(_Ctx(), 'P1', lone, source)
check(source['via'] == 'band' and source['joint'] is None and single['class'] == _cat.SINGLE
      and single['found_in'] == 'upper' and single['joint_snr'] is None and '3 usable antennas' in single['note'],
      'a field with one band imaged has no joint image and is decided on that band')
unimaged = {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': dict(short, ra=270.0, dec=-25.0)}
bare = _cat.field_row_for(_Ctx(), 'P1', unimaged, _img.find_source(_Ctx(), 'P1', unimaged, None))
check(bare['class'] == _cat.NO_DATA and '3 usable antennas' in bare['note'],
      'a field with no image has no source and keeps one row')
_img.pixel_value = real_pixel
_cat.uvfit.fit_point = real_fit

# --- what is reported of a band that counts: the residual rms, and the primary beam taken out
at = {'pixel': [50, 50], 'peak': 1e-3, 'snr': 9.0}
check(_cat.band_snr(at, {'clean_pixel': [50, 50], 'resid_rms': 5e-5}) == 20.0
      and _cat.band_snr(at, {'clean_pixel': [60, 60], 'resid_rms': 5e-5}) is None
      and _cat.band_snr(at, {'clean_pixel': [50, 50]}) is None,
      'the reported SNR of a band is its peak over the residual rms of the image cleaned at that pixel')
from brightpipe import schedule as _sched
half_power = math.degrees(_sched.PB_HALF_POWER_X * 299792458.0 / (math.pi * _sched.PB_DIAMETER_M * 7.632e9)) * 60.0
off = {'pointing_offset_arcmin': half_power, 'freq': 7.632e9}
flux, err, note = _cat.beam_corrected(1e-3, 1e-4, off)
check(_cat.beam_gain(off) == 0.5 and abs(flux - 2e-3) < 1e-12 and note is None
      and abs(err - math.hypot(1e-4, 1e-3 * _sched.PB_ERROR_AT_HALF) / 0.5) < 1e-12,
      'a flux is divided by the beam gain and takes the beam error in quadrature: 12% at half power')
check(_cat.beam_corrected(1e-3, -1.0, off) == (2e-3, -1.0, None)
      and _cat.beam_corrected(1e-3, 1e-4, {'pointing_offset_arcmin': 0.0, 'freq': 7.632e9}) == (1e-3, 1e-4, None)
      and _cat.beam_corrected(1e-3, 1e-4, {'freq': 7.632e9}) == (1e-3, 1e-4, None)
      and _cat.beam_corrected(None, None, off) == (None, None, None),
      'a limit stays a limit, a source on the axis is untouched, and a field with no offset in the key is left alone')
far = _cat.beam_corrected(1e-3, 1e-4, {'pointing_offset_arcmin': 4.9, 'freq': 7.632e9})
check(far[0] is None and far[1] is None and 'under 0.2' in far[2],
      'under 20% of the beam a band gets no flux, and the note says why')

class _Quiet:
    sources = {'P1': {'lower': {'neg_peak_snr': 5.2}, 'upper': {'neg_peak_snr': 5.8}},
               'P2': {'lower': {'neg_peak_snr': 6.9}, 'upper': {'skipped': 'x'}},
               'CAL': {'lower': {'neg_peak_snr': 9.0}}}
    detections = {'P1': {'joint': {'neg_snr': 5.4}}, 'P2': {'joint': {'neg_snr': 7.0}}}
ceiling = _cat.session_ceiling(_Quiet(), [{'field': 'P1', 'class': 'none'}, {'field': 'P2', 'class': _cat.SINGLE}])
check(ceiling['snr'] == 5.8 and ceiling['field'] == 'P1' and ceiling['subband'] == 'upper' and ceiling['images'] == 2,
      'the noise ceiling is the deepest negative among the images of fields with nothing found')
check(ceiling['joint'] == {'snr': 5.4, 'field': 'P1', 'images': 1},
      'the same is measured on the joint images of those fields')

class _Old:
    sources = {'P1': {}}
    detections = {'P1': []}
    def is_science(self, name):
        return True
    def wanted(self, name):
        return True
try:
    _cat.check_sources(_Old())
    refused = False
except RuntimeError as e:
    refused = 'rerun with -f imaging' in str(e)
_Old.detections = {'P1': {'home': 'lower', 'bands': {}}}
try:
    _cat.check_sources(_Old())
    refused_band = False
except RuntimeError as e:
    refused_band = 'rerun with -f imaging' in str(e)
_Old.detections = {'P1': None}
_cat.check_sources(_Old())
check(refused and refused_band,
      'the catalog step refuses a session imaged before the joint image decided the source, and takes a field with none')

# --- two phase centers on one source are one candidate, across RA = 0 too; the stronger is primary
pair = [{'pc_ra': 359.99999, 'pc_dec': -25.0, 'lower_detect_snr': 7.0, 'upper_detect_snr': None},
        {'pc_ra': 0.00001, 'pc_dec': -25.0, 'lower_detect_snr': 9.0, 'upper_detect_snr': 8.0},
        {'pc_ra': 10.0, 'pc_dec': -25.0, 'lower_detect_snr': None, 'upper_detect_snr': None}]
_cat.cluster(pair)
check(pair[0]['candidate_id'] == pair[1]['candidate_id'] != pair[2]['candidate_id']
      and not pair[0]['is_primary'] and pair[1]['is_primary'] and pair[2]['is_primary'],
      'cluster: centers within an arcsec share a candidate id across RA = 0, and the stronger one is primary')
check(_sched.pointing_number('P211P00') == 'P211' and _sched.pointing_number('1727-29A') == '',
      'pointing_number takes the pointing from a phase center name, and nothing from any other')

# --- the flag suggestions: bad solutions close in time are one stretch, a short one is dropped
from brightpipe.steps import apriorical as _apr
times = np.arange(0.0, 3000.0, 30.0)
d = {'time': times}
values = np.full(times.size, 40.0)
bad = np.zeros(times.size, bool)
bad[10:20] = True
bad[60] = True
values[bad] = 400.0
stretches = _apr.bad_stretches(d, values, np.ones(times.size, bool), bad)
check(len(stretches) == 1 and stretches[0] == (300.0 - 15.0, 570.0 + 15.0, 400.0),
      'bad_stretches: ten bad solutions in a row are one stretch, half a spacing past its ends; a lone one is too short')

# --- one fill rule for the classes on every plot
from brightpipe.plots import style as _style, images as _images
check(_style.class_fill(_cat.DUAL, 'k') == {'mfc': 'k'} and _style.class_fill(_cat.SINGLE, 'k')['fillstyle'] == 'left'
      and _style.class_fill(_cat.CANDIDATE, 'k') == {'mfc': 'white'} and _style.class_fill('none', 'k') is None,
      'class_fill: full, half and white for the three found classes, nothing for the rest')
check(_images.class_marker('none', 'k')['ms'] == _images.QUIET_MS and _images.class_marker(_cat.SINGLE, 'k')['ms'] == _images.FOUND_MS
      and sky.center_style({'inside': True, 'on_disk': True, 'class': _cat.SINGLE})['fillstyle'] == 'left',
      'the catalog scatter plots and the sky plots take the same fill; a field with nothing found is a small dot')

# --- the measurements live in reports/splits.json, the run in state.json
import ast
assigned = []
for node in ast.parse(open(_layout.__file__).read()).body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            assigned.append(target.id)
twice = sorted(name for name in set(assigned) if assigned.count(name) > 1)
check(twice == [], f'no name in layout.py is assigned twice {twice}')
check(_layout.SPLITS == 'splits' and _layout.split_ms('P1P00', 'lower') == os.path.join('splits', 'P1P00_lower.ms')
      and _layout.SPLIT_REPORT == os.path.join('reports', 'splits.json'),
      'the split MSs go to splits/<field>_<subband>.ms and the records to reports/splits.json')
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435C')
    os.makedirs(run)
    ctx = PipelineContext.load(run)
    ctx.save()
    os.makedirs(ctx.path(_layout.split_ms('P1P00', 'lower')))      # as applysplit leaves it
    splits_path = os.path.join(run, 'reports', 'splits.json')
    check(not os.path.exists(splits_path), 'a session with nothing measured writes no splits.json')
    ctx.sources = {'P1P00': {'lower': {'field': 'P1P00', 'subband': 'lower', 'rms': 0.001}}}
    ctx.detections = {'P1P00': {'home': 'lower', 'bands': {}}}
    ctx.status['imaging'] = True
    ctx.save()
    on_disk = json.load(open(os.path.join(run, 'state.json')))
    split_file = json.load(open(splits_path))
    check('sources' not in on_disk['state'] and 'detections' not in on_disk['state']
          and split_file == {'sources': ctx.sources, 'detections': ctx.detections},
          'save: the split records and the detections go to reports/splits.json, and state.json holds neither')
    again = PipelineContext.load(run)
    check(again.sources == ctx.sources and again.detections == ctx.detections and again.is_complete('imaging'),
          'load: the two files come back as one context')
    check(os.path.isfile(splits_path) and os.path.isdir(os.path.join(run, 'splits', 'P1P00_lower.ms')),
          'with the splits folder in place the records are still written as a file, beside it and not in it')

    # a session written before the split: state.json holds the records, with keys since retired
    old = json.load(open(os.path.join(run, 'state.json')))
    old['state']['sources'] = {'P2P00': {'upper': {'field': 'P2P00', 'subband': 'upper', 'rms': 0.002,
                                                   'pb_gain': 0.5, 'match_snr': None}}}
    old['state']['detections'] = None
    json.dump(old, open(os.path.join(run, 'state.json'), 'w'))
    older = PipelineContext.load(run)
    check(list(older.sources) == ['P2P00'] and older.detections is None,
          'load: a state.json that still holds the records is believed over a splits.json beside it')
    check(older.sources['P2P00']['upper'] == {'field': 'P2P00', 'subband': 'upper', 'rms': 0.002},
          'load: the retired keys of a split record are dropped')
    older.save()
    check('sources' not in json.load(open(os.path.join(run, 'state.json')))['state']
          and list(json.load(open(splits_path))['sources']) == ['P2P00'],
          'the first save of an older session moves its records to reports/splits.json')
    fresh = PipelineContext.load(run, restart=True)
    fresh.save()
    check(json.load(open(splits_path)) == {'sources': {}, 'detections': None},
          'a restart leaves no measurement of the earlier run behind')

# --- provenance: the software a step ran under and the files in input/
import io, hashlib
from brightpipe import provenance as _prov, pipeline as _pipe, __version__ as _version
soft = _prov.software()
check(soft['brightpipe'] == _version and set(soft) == {'brightpipe', 'commit', 'modified', 'casa', 'pybdsf', 'python'},
      'software: the version the package states, with the commit, CASA, PyBDSF and Python beside it')
check(_prov.code({'brightpipe': '0.3', 'commit': 'abc1234', 'modified': True}) == 'brightpipe 0.3 (abc1234, modified)'
      and _prov.code({'brightpipe': '0.3', 'commit': None, 'modified': None}) == 'brightpipe 0.3'
      and _prov.code(None) == 'no record',
      'code: the commit in brackets, marked when the tree was modified; the version alone outside a checkout')
with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'BB435C')
    os.makedirs(os.path.join(run, 'input'))
    big = os.path.join(run, 'input', 'big.idifits')
    with open(os.path.join(run, 'input', 'bb435c_mpc.key'), 'w') as f:
        f.write('key')
    with open(big, 'wb') as f:
        f.write(b'0' * 100)
    ctx = PipelineContext.load(run)
    check(ctx.ran == {} and ctx.inputs is None, 'a new session has no record of what ran or of its inputs')
    keep = _prov.DIGEST_MAX_BYTES
    _prov.DIGEST_MAX_BYTES = 50
    _pipe.check_inputs(ctx)
    check(ctx.inputs == [{'name': 'bb435c_mpc.key', 'bytes': 3, 'sha256': hashlib.sha256(b'key').hexdigest()},
                         {'name': 'big.idifits', 'bytes': 100, 'sha256': None}],
          'inputs: every file of input/ by name and size, a sha256 for the small ones only')
    ctx.status['importdata'] = True
    with open(big, 'ab') as f:
        f.write(b'1')
    out = io.StringIO()
    with _ctxlib.redirect_stdout(out):
        _pipe.check_inputs(ctx)
    check('big.idifits' in out.getvalue() and 'bb435c_mpc.key' not in out.getvalue() and ctx.inputs[1]['bytes'] == 100,
          'a file of input/ that changed after the import is named, and the record keeps what was imported')
    with open(os.path.join(run, 'input', 'bb435clog.vlba'), 'w') as f:
        f.write('log')
    with open(os.path.join(run, 'input', 'notes.txt'), 'w') as f:
        f.write('notes')
    out = io.StringIO()
    with _ctxlib.redirect_stdout(out):
        _pipe.check_inputs(ctx)
    check('notes.txt' in out.getvalue() and 'log.vlba' not in out.getvalue(),
          'an observing log added to input/ after the import is no change; another added file is')
    os.remove(os.path.join(run, 'input', 'notes.txt'))
    ctx.status.pop('importdata')
    _pipe.check_inputs(ctx)
    check([(e['name'], e['bytes']) for e in ctx.inputs] == [('bb435c_mpc.key', 3), ('bb435clog.vlba', 3), ('big.idifits', 101)],
          'with the import due again the record takes the files as they are, the log among them')
    altered = [dict(e) for e in ctx.inputs]
    altered[1]['bytes'] = 4
    removed = [ctx.inputs[0], ctx.inputs[2]]
    check(_prov.changed_inputs(ctx.inputs, altered) == ['bb435clog.vlba'] and _prov.changed_inputs(ctx.inputs, removed) == ['bb435clog.vlba'],
          'an observing log that was recorded and then altered or removed is named')
    _prov.DIGEST_MAX_BYTES = keep
    ctx.ran['catalog'] = dict(soft, finished=_prov.stamp())
    ctx.save()
    again = PipelineContext.load(run)
    check(again.ran == ctx.ran and again.inputs == ctx.inputs, 'what ran and the inputs survive a save and a load')
    clean = {'brightpipe': '0.3', 'commit': 'abc1234', 'modified': False}
    for step in _prov.CODE_STEPS:
        ctx.ran[step] = dict(clean)
    check(_prov.session_code(ctx) == 'brightpipe 0.3 (abc1234)', 'session_code: one clean commit behind the three steps')
    ctx.ran['catalog']['modified'] = True
    check(_prov.session_code(ctx) is None, 'session_code: a step run on modified code cannot be matched')
    ctx.ran['catalog'] = dict(clean, commit='def5678')
    check(_prov.session_code(ctx) is None, 'session_code: steps run under two commits cannot be matched')
    del ctx.ran['catalog']
    check(_prov.session_code(ctx) is None, 'session_code: a step without a record cannot be matched')

print('\nALL CHECKS PASSED')
