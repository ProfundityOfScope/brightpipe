import os, sys, json, types, tempfile, importlib

PKG_ROOT = sys.argv[1]
sys.path.insert(0, PKG_ROOT)

# Stub the CASA-only deps so step modules import without CASA
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)

from brightpipe.config import Config
from brightpipe.context import PipelineContext, CalTable
from brightpipe import layout as _layout
import numpy as np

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
    check(_prov.session_code(ctx) == 'imaging: brightpipe 0.3 (abc1234); catalog: brightpipe 0.3 (def5678); '
          'association: brightpipe 0.3 (abc1234)' and _prov.step_codes(ctx) == _prov.session_code(ctx),
          'session_code: steps run under two commits are named step by step, so a session cataloged again under a '
          'later commit still matches one that went the same way')
    del ctx.ran['catalog']
    check(_prov.session_code(ctx) is None, 'session_code: a step without a record cannot be matched')

print('\nALL CHECKS PASSED')
