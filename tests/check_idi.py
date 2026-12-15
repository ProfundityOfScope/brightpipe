import os, sys, json, types, tempfile, io, contextlib, re
import numpy as np
sys.path.insert(0, sys.argv[1])
KEY = os.path.join(sys.argv[1], 'tests', 'data', 'bb435o_mpc.key')


def put_key(run, code):
    """Copy the real BB435O key into a test run dir under the session's code"""
    text = re.sub(r"expcode\s*=\s*'[^']+'", f"expcode  = '{code}'", open(KEY).read())
    with open(os.path.join(run, f'{code.lower()}_mpc.key'), 'w') as f:
        f.write(text)
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)

from astropy.io import fits
from astropy.time import Time
from brightpipe import idi
from brightpipe.context import PipelineContext
from brightpipe.steps import prepwork


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)


ANTS = ['FD', 'PT', 'KP', 'LA']


def make_idi(path, with_tsys=True, gc_missing=('LA',), nrow=200, tsys_missing=(), no_data=()):
    """``tsys_missing`` antennas get no Tsys rows; ``no_data`` antennas are on no baseline"""
    jd0 = Time('2024-03-01', scale='utc').jd
    pairs = []
    for i in range(1, 5):
        for j in range(i + 1, 5):
            if ANTS[i - 1] not in no_data and ANTS[j - 1] not in no_data:
                pairs.append(256 * i + j)
    ag = fits.BinTableHDU.from_columns([
        fits.Column(name='ANNAME', format='8A', array=np.array(ANTS)),
        fits.Column(name='NOSTA', format='1J', array=np.arange(1, 5)),
    ], name='ARRAY_GEOMETRY')
    ag.header['RDATE'] = '2024-03-01'
    uv = fits.BinTableHDU.from_columns([
        fits.Column(name='DATE', format='1D', array=np.full(nrow, jd0)),
        fits.Column(name='TIME', format='1D', array=np.linspace(0.10, 0.40, nrow)),
        fits.Column(name='BASELINE', format='1J', array=np.resize(pairs, nrow)),
        fits.Column(name='FLUX', format='16E', array=np.zeros((nrow, 16), 'f4')),
    ], name='UV_DATA')
    hdus = [fits.PrimaryHDU(), ag, uv]
    if with_tsys:
        rng = np.random.default_rng(0)
        t = np.tile(np.linspace(0.11, 0.39, 10), 4)
        tsys = rng.uniform(25, 180, (40, 8)).astype('f4')
        tsys[3, :] = 999.9          # one bad row
        number = np.repeat(np.arange(1, 5), 10)
        has = np.array([ANTS[k - 1] not in tsys_missing for k in number])
        hdus.append(fits.BinTableHDU.from_columns([
            fits.Column(name='TIME', format='1D', array=t[has]),
            fits.Column(name='ANTENNA_NO', format='1J', array=number[has]),
            fits.Column(name='TSYS_1', format='8E', array=tsys[has]),
        ], name='SYSTEM_TEMPERATURE'))
    keep = [i + 1 for i, a in enumerate(ANTS) if a not in gc_missing]
    n = len(keep)
    hdus.append(fits.BinTableHDU.from_columns([
        fits.Column(name='ANTENNA_NO', format='1J', array=np.array(keep)),
        fits.Column(name='TYPE_1', format='8J', array=np.full((n, 8), 2)),
        fits.Column(name='NTERM_1', format='8J', array=np.full((n, 8), 3)),
        fits.Column(name='SENS_1', format='8E', array=np.full((n, 8), 0.119)),
        fits.Column(name='GAIN_1', format='24E', array=np.tile([1.0, 0.0, 0.0] * 8, (n, 1))),
    ], name='GAIN_CURVE'))
    hdus.append(fits.BinTableHDU.from_columns([
        fits.Column(name='TIME', format='1D', array=np.zeros(1)),
    ], name='PHASE-CAL'))
    hdus.append(fits.BinTableHDU.from_columns([
        fits.Column(name='SOURCE_ID', format='1J', array=np.array([1, 2, 3])),
        fits.Column(name='SOURCE', format='16A', array=np.array(['NRAO530', 'P211P00', '1953-015'])),
    ], name='SOURCE'))
    fits.HDUList(hdus).writeto(path, overwrite=True)


# --- filename parsing
p = idi.parse_filename('/x/VLBA_BB435C_bb435c_BIN0_SRC1_0_20240301T000000.idifits')
check(p == {'session': 'BB435C', 'bin': 0, 'src': 1}, f'parse_filename: {p}')
check(idi.parse_filename('random.idifits') is None, 'parse_filename rejects other names')

with tempfile.TemporaryDirectory() as tmp:
    run = os.path.join(tmp, 'bb435c'); os.makedirs(run)
    f0 = os.path.join(run, 'VLBA_BB435C_bb435c_BIN0_SRC0_0_20240301.idifits')
    f1 = os.path.join(run, 'VLBA_BB435C_bb435c_BIN0_SRC1_0_20240301.idifits')
    make_idi(f0, with_tsys=True, gc_missing=())
    make_idi(f1, with_tsys=True, gc_missing=())
    put_key(run, 'BB435C')

    # --- inspect directly, including C-like and incomplete files made on the side
    fC = os.path.join(tmp, 'VLBA_BB435C_bb435c_BIN0_SRC9_0_x.idifits'); make_idi(fC, with_tsys=False)
    fL = os.path.join(tmp, 'VLBA_BB435C_bb435c_BIN0_SRC8_0_x.idifits'); make_idi(fL, with_tsys=True, gc_missing=('LA',))
    r0, r1, rC, rL = idi.inspect(f0), idi.inspect(f1), idi.inspect(fC), idi.inspect(fL)
    check(rC['tsys'] is None and r1['tsys'] is not None, 'inspect sees missing vs present SYSTEM_TEMPERATURE')
    check(r1['tsys']['antennas']['FD']['bad'] == 8, 'bad (999.9) Tsys values counted')
    check(set(r1['tsys']['antennas']) == set(ANTS), 'Tsys coverage per antenna')
    check(rL['gain_curve']['missing_antennas'] == ['LA'], 'GAIN_CURVE missing antenna detected')
    check(idi.check_tables(r1) == [], 'complete file passes check_tables')
    check(any('SYSTEM_TEMPERATURE' in p for p in idi.check_tables(rC)), 'missing Tsys table reported')
    check(idi.check_tables(rL) == ['no gain-curve row for LA (99 visibility rows)']
          and idi.check_tables(rL, tsys_missing_ok=['la']) == [],
          'missing gain-curve row reported; tsys_missing_ok silences it')
    check('rows_per_antenna' not in r1['uv'] and rL['uv']['rows_per_antenna'] == {'FD': 101, 'PT': 100, 'KP': 100, 'LA': 99}
          and idi.summary(r1).endswith('check: ok'),
          'the visibilities are counted per antenna only in a file where an antenna lacks an entry')
    fK = os.path.join(tmp, 'VLBA_BB435C_bb435c_BIN0_SRC5_0_x.idifits')
    make_idi(fK, gc_missing=(), tsys_missing=('KP',), no_data=('KP',))
    fD = os.path.join(tmp, 'VLBA_BB435C_bb435c_BIN0_SRC6_0_x.idifits')
    make_idi(fD, gc_missing=(), tsys_missing=('KP',))
    rK, rD = idi.inspect(fK), idi.inspect(fD)
    check(idi.check_tables(rK) == ['no Tsys for KP (no visibilities in this file)']
          and idi.check_tables(rD) == ['no Tsys for KP (100 visibility rows)']
          and 'missing: KP (no visibilities in this file)' in idi.summary(rK)
          and idi.summary(rD).endswith('check: no Tsys for KP (100 visibility rows)')
          and idi.summary(rD, tsys_missing_ok=['KP']).endswith('check: ok'),
          'an antenna without Tsys is named with what the file holds of it: no visibilities, or how many rows')
    r0['tsys'] = None  # not used below
    r0 = idi.inspect(f0)
    check(abs(r1['gain_curve']['antennas']['FD']['pol1']['sens'][0] - 0.119) < 1e-6, 'DPFU read')
    check(r1['uv']['rows'] == 200 and r1['uv']['start'].startswith('2024-03-01 02:24'), f'UV span: {r1["uv"]}')
    check(r1['phase_cal'], 'PHASE-CAL presence flagged')
    json.dumps([r0, r1])
    print('PASS reports are JSON serializable')
    print(idi.summary(r0)); print(idi.summary(r1))

    # --- standalone CLI
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = idi.main([fC, f1])
    check(rc == 0 and 'MISSING' in buf.getvalue(), 'CLI summary works')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        idi.main([f1, '--json'])
    check(json.loads(buf.getvalue())[0]['file'].endswith('.idifits'), 'CLI --json works')

    # --- prepwork end to end (no CASA needed)
    os.chdir(tmp)
    ctx = PipelineContext.load(run)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prepwork.run(ctx)
    out = buf.getvalue()
    check(not os.path.exists(f0) and os.path.exists(ctx.path('input', os.path.basename(f0))), 'idifits staged')
    check(ctx.session_code == 'BB435C' and 'phase centers SRC0, SRC1' in out, f'session code recorded and the phase centers named: {ctx.session_code}')
    check('warning' not in out, 'no dirname warning when the code matches (case-insensitive)')
    check(os.path.exists(ctx.path('reports/idi_tables.json')), 'idi_tables.json written')
    check(os.path.exists(ctx.path('input/bb435c_mpc.key')) and os.path.exists(ctx.path('reports/schedule.json')), 'key staged and schedule.json written')
    check(len(ctx.fields) == 82 and ctx.is_science('P211P00') and ctx.is_calibrator('1329-049'), 'ctx.fields populated from the key')
    rep = json.load(open(ctx.path('reports/idi_tables.json')))
    check(len(rep) == 2 and rep[0]['tsys'] is not None, 'report lists both files')
    check('calibration tables complete' in out and '2 of 2 files pass the table check' in out
          and out.count('check: ok') == 2,
          'prepwork passes the table check on complete files and says so for each')
    state = json.load(open(ctx.path('state.json')))
    check(state['state']['session_code'] == 'BB435C', 'session_code persisted')

    # --- prepwork is the break point: a file without Tsys stops it, naming the problem
    runC = os.path.join(tmp, 'BB435Cnotsys'); os.makedirs(runC)
    make_idi(os.path.join(runC, 'VLBA_BB435C_bb435c_BIN0_SRC0_0_x.idifits'), with_tsys=False, gc_missing=())
    put_key(runC, 'BB435C')
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            prepwork.run(PipelineContext.load(runC))
        check(False, 'prepwork stops on a file without Tsys')
    except RuntimeError as e:
        check('SYSTEM_TEMPERATURE' in str(e) and 'by hand' in str(e), 'prepwork stops on a file without Tsys and says what to do')
    runK = os.path.join(tmp, 'BB435Dnokp'); os.makedirs(runK)
    make_idi(os.path.join(runK, 'VLBA_BB435D_bb435d_BIN0_SRC0_0_x.idifits'), gc_missing=())
    make_idi(os.path.join(runK, 'VLBA_BB435D_bb435d_BIN0_SRC5_0_x.idifits'), gc_missing=(), tsys_missing=('KP',), no_data=('KP',))
    put_key(runK, 'BB435D')
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            prepwork.run(PipelineContext.load(runK))
        check(False, 'prepwork stops on an antenna without Tsys in one file')
    except RuntimeError as e:
        out = buf.getvalue()
        check('SRC5_0_x.idifits: no Tsys for KP (no visibilities in this file)' in str(e) and 'SRC0' not in str(e)
              and out.count('check: ok') == 1 and out.count('check: no Tsys for KP') == 1
              and '1 of 2 files pass the table check' in out and out.index('SRC0') < out.index('SRC5'),
              'before prepwork stops, every file is printed with its verdict and the count that pass')
    runL = os.path.join(tmp, 'BB435Dnola'); os.makedirs(runL)
    make_idi(os.path.join(runL, 'VLBA_BB435D_bb435d_BIN0_SRC0_0_x.idifits'), with_tsys=True, gc_missing=('LA',))
    put_key(runL, 'BB435D')
    ctxL = PipelineContext.load(runL)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            prepwork.run(ctxL)
        check(False, 'prepwork stops on an antenna without a gain-curve row')
    except RuntimeError as e:
        check('gain-curve row for LA' in str(e), 'prepwork stops on an antenna without a gain-curve row')
    ctxL.config.tsys_missing_ok = ['LA']
    with contextlib.redirect_stdout(io.StringIO()):
        prepwork.run(ctxL)
    print('PASS tsys_missing_ok lets prepwork proceed for a never-observed antenna')

    # --- mixed sessions in one dir is an error
    run2 = os.path.join(tmp, 'BB435DE'); os.makedirs(run2)
    make_idi(os.path.join(run2, 'VLBA_BB435D_bb435d_BIN0_SRC0_0_x.idifits'), gc_missing=())
    make_idi(os.path.join(run2, 'VLBA_BB435E_bb435e_BIN0_SRC0_0_x.idifits'), gc_missing=())
    put_key(run2, 'BB435D')
    ctx2 = PipelineContext.load(run2)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            prepwork.run(ctx2)
        check(False, 'mixed sessions rejected')
    except RuntimeError as e:
        check('more than one session' in str(e), 'mixed sessions rejected')

    # --- dirname mismatch only warns
    run3 = os.path.join(tmp, 'segment_three'); os.makedirs(run3)
    make_idi(os.path.join(run3, 'VLBA_BB435F_bb435f_BIN0_SRC0_0_x.idifits'), gc_missing=())
    put_key(run3, 'BB435F')
    ctx3 = PipelineContext.load(run3)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prepwork.run(ctx3)
    check('warning: session code BB435F' in buf.getvalue(), 'dirname mismatch warns but continues')

with tempfile.TemporaryDirectory() as tmp:
    p = os.path.join(tmp, 'VLBA_BB435X_bb435x_BIN0_SRC0_0_20240301T000000.idifits')
    make_idi(p)
    check(idi.inspect(p)['sources'] == ['1953-015', 'NRAO530', 'P211P00'], 'inspect lists the SOURCE table names')

print('\nALL IDI CHECKS PASSED')
