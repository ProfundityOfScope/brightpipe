import os, sys, types, tempfile, re, io, contextlib, math
from collections import Counter
import numpy as np
sys.path.insert(0, sys.argv[1])
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)
from astropy.io import fits
from brightpipe import schedule
from brightpipe.context import PipelineContext
from brightpipe.steps import prepwork

ROOT = sys.argv[1]
O = os.path.join(ROOT, 'tests', 'data', 'bb435o_mpc.key')
S = os.path.join(ROOT, 'tests', 'data', 'bb435s_mpc.key')


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)


# --- BB435O
fo = schedule.fields_from_key(O)
roles = Counter(f['role'] for f in fo.values())
check(len(fo) == 82, f'O: 82 fields ({len(fo)})')
check(roles == {'science': 53, 'amp_cal': 11, 'phase_cal': 18}, f'O: roles {dict(roles)}')
check(fo['1727-29A']['role'] == 'science' and fo['1727-29A']['pointing'] == '1727-29A'
      and fo['1727-29A']['pointing_offset_arcmin'] == 0.0, 'O: centerless target pointing is science under its own name')
p285 = [n for n, f in fo.items() if f['pointing'] == '1953-015']
check(len(p285) == 8 and 'P285p08' in p285 and 'P285p05' not in p285, f'O: 1953-015 has 8 centers {p285}')
check(abs(fo['P221p02']['pointing_offset_arcmin'] - 3.5) < 0.1 and fo['P221p03']['pointing_offset_arcmin'] < 0.01,
      'O: pointing offsets (P221p02 3.5\', P221p03 on axis)')
check(fo['P211p00']['vlass'] == 'V1Q J171111.48-300334.0' and fo['1329-049']['vlass'] is None, 'O: VLASS names on centers only')
check(schedule.role_of(fo, 'nrao530 ') in schedule.CAL_ROLES and schedule.role_of(fo, 'p211P02') == 'science',
      'O: lookups ignore case and whitespace (NRAO530 has a trailing space in the key)')
check(schedule.unexplained_fields(fo, ['P211P00', '1727-29A', 'FOO']) == ['FOO'], 'O: unexplained fields reported')
check(schedule.unexplained_sources(fo, ['P211P00', '1953-015', 'FOO']) == ['FOO'],
      'O: a pointing name in the IDI SOURCE table counts as explained')
check(schedule.role_of(fo, 'FOO', {'foo': 'science'}) == 'science', 'O: config override explains a field')
try:
    schedule.role_of(fo, 'FOO', {'FOO': 'target'}); check(False, 'bad override role rejected')
except ValueError as e:
    check('target' in str(e), 'bad override role rejected')
check(not any(f['duplicate_of'] for f in fo.values()), 'O: no duplicate phase centers')
check(all(f['pointing'] not in fo for f in fo.values() if f['role'] == 'science' and f['pointing'] != f['name']),
      'O: a pointing with centers is not itself a field')
check(fo['1329-049']['n_scans'] == 1 and fo['1329-049']['dwell_s'] == 60.0, 'O: scan counts and dwell carried')

# --- BB435S
fs = schedule.fields_from_key(S)
roles = Counter(f['role'] for f in fs.values())
centerless = sorted(n for n, f in fs.items() if f['role'] == 'science' and f['pointing'] == n)
check(len(fs) == 86 and roles['science'] == 49, f'S: 86 fields, 49 science ({len(fs)}, {roles["science"]})')
check(centerless == ['1456+415', '1620-231', '1706-214', '1727-29A', '1734-24A'], f'S: centerless targets {centerless}')
check(fs['P196p02']['pointing'] == '1609-385', 'S: center -> pointing')

# --- geometry helpers
check(abs(schedule.hms_to_deg('17:30:21.3370') - 262.5889) < 1e-3 and abs(schedule.dms_to_deg('-29:10:12.845') + 29.17023) < 1e-4, 'hms/dms conversion')
check(abs(schedule.pb_gain(0.0, 4.4e9) - 1.0) < 1e-9 and abs(schedule.pb_gain(3.5, 7.8e9) - 0.300) < 0.005
      and abs(schedule.pb_gain(3.5, 4.4e9) - 0.701) < 0.005,
      'pb_gain: the Airy pattern of a 25 m dish, 1 on axis, 0.30 at 3.5\' and 7.8 GHz, 0.70 at 4.4 GHz')
half = math.degrees(schedule.PB_HALF_POWER_X * 299792458.0 / (math.pi * schedule.PB_DIAMETER_M * 7.632e9)) * 60.0
check(abs(schedule.pb_gain(half, 7.632e9) - 0.5) < 1e-4 and abs(2 * half - 5.56) < 0.01
      and abs(schedule.pb_error(half, 7.632e9) - schedule.PB_ERROR_AT_HALF) < 1e-9
      and abs(schedule.pb_error(half / 2, 7.632e9) - schedule.PB_ERROR_AT_HALF / 2) < 1e-9 and schedule.pb_error(0.0, 7.632e9) == 0.0,
      'the beam is 5.56\' wide at half power at 7.63 GHz, and its error is 12% there and linear in the offset')

# --- duplicates: synthetic pointing with two centers 0.02" apart
with tempfile.TemporaryDirectory() as tmp:
    k = os.path.join(tmp, 'x_mpc.key')
    with open(k, 'w') as f:
        f.write("expcode  = 'BB435X'\n"
                "srccat /\n"
                "source='1234+567'  RA=12:34:56.0000  DEC=+56:07:08.000  EQUINOX='J2000' // TAG\n"
                "source='P001p00'   RA=12:34:56.0000  DEC=+56:07:08.000  EQUINOX='J2000' // V1Q J123456.00+560708.0\n"
                "source='P001p01'   RA=12:34:56.0010  DEC=+56:07:08.010  EQUINOX='J2000' // V1Q J123456.00+560708.0\n"
                "source='P001p02'   RA=12:34:40.0000  DEC=+56:09:08.000  EQUINOX='J2000' // V1Q J123440.00+560908.0\n"
                "source='0000+000'  RA=00:00:00.0000  DEC=+00:00:00.000  EQUINOX='J2000' // CAL\n"
                "endcat /\n"
                "pcenters /\nname='1234+567_pcn' sources='P001p00','P001p01','P001p02' /\nendcent /\n"
                "  source= 0000+000  dwell=   30.0  centers='' / ! scan 1 num_sta 8 object: primary target phase calibrator prior\n"
                "  source= 1234+567  dwell=  210.0  centers='1234+567_pcn' / ! scan 2 num_sta 8 object: primary target\n")
    fx = schedule.fields_from_key(k)
    check(fx['P001p01']['duplicate_of'] == 'P001p00' and fx['P001p02']['duplicate_of'] is None and fx['P001p00']['duplicate_of'] is None,
          'duplicate center within 1" marked, distinct center not')
    check(fx['0000+000']['role'] == 'phase_cal' and len(fx) == 4, 'synthetic key roles')
    check('duplicate' in schedule.summary(fx), 'summary mentions duplicates')
    # label-less key falls back to // TAG and // CAL
    with open(k, 'w') as f:
        f.write("source='A' RA=01:00:00.0 DEC=+01:00:00.0 EQUINOX='J2000' // TAG\n"
                "source='B' RA=02:00:00.0 DEC=+02:00:00.0 EQUINOX='J2000' // CAL\n"
                "  source= A  dwell= 210.0 /\n  source= B  dwell= 30.0 /\n")
    fx = schedule.fields_from_key(k)
    check(fx['A']['role'] == 'science' and fx['B']['role'] == 'phase_cal', 'TAG/CAL comments classify when object: labels are absent')
    # scanned source missing from the catalog (the BB435ZZ template does this): kept, no position
    with open(k, 'w') as f:
        f.write("source='B' RA=02:00:00.0 DEC=+02:00:00.0 EQUINOX='J2000' // CAL\n"
                "  source= A  dwell= 210.0 / ! scan 1 object: primary target\n  source= B  dwell= 30.0 /\n")
    fx = schedule.fields_from_key(k)
    check(fx['A']['role'] == 'science' and fx['A']['ra'] is None and 'note' in fx['A'] and 'no position' in schedule.summary(fx),
          'scanned source missing from the catalog is kept without a position')
    try:
        schedule.fields_from_key(k, strict=True); check(False, 'strict mode raises on a missing catalog entry')
    except ValueError as e:
        check("'A'" in str(e), 'strict mode raises on a missing catalog entry')
    with open(k, 'w') as f:
        f.write("source='A' RA=01:00:00.0 DEC=+01:00:00.0 EQUINOX='J2000'\n  source= A  dwell= 210.0 /\n")
    try:
        schedule.fields_from_key(k); check(False, 'unclassifiable source raises')
    except ValueError as e:
        check("'A'" in str(e), 'unclassifiable source raises naming it')

    # --- find_key
    d = os.path.join(tmp, 'd'); os.makedirs(d)
    try:
        schedule.find_key(d); check(False, 'find_key: none')
    except FileNotFoundError as e:
        check('_mpc.key' in str(e), 'find_key: no key -> FileNotFoundError naming _mpc.key')
    open(os.path.join(d, 'bb435x.key'), 'w').close()
    try:
        schedule.find_key(d); check(False, 'find_key: plain only')
    except FileNotFoundError as e:
        check('phase centers' in str(e), 'find_key: plain .key refused with reason')
    open(os.path.join(d, 'bb435x_mpc.key'), 'w').close()
    check(schedule.find_key(d).endswith('bb435x_mpc.key'), 'find_key: the mpc key wins')
    open(os.path.join(d, 'other_mpc.key'), 'w').close()
    try:
        schedule.find_key(d); check(False, 'find_key: two mpc')
    except RuntimeError:
        check(True, 'find_key: two mpc keys is an error')

    # --- prepwork end to end with a synthetic idifits and the real O key
    run = os.path.join(tmp, 'BB435O'); os.makedirs(run)
    ag = fits.BinTableHDU.from_columns([
        fits.Column(name='ANNAME', format='8A', array=np.array(['FD', 'PT'])),
        fits.Column(name='NOSTA', format='1J', array=np.arange(1, 3))], name='ARRAY_GEOMETRY')
    ag.header['RDATE'] = '2022-09-23'
    tsys = fits.BinTableHDU.from_columns([
        fits.Column(name='TIME', format='1D', array=np.array([0.1, 0.1])),
        fits.Column(name='ANTENNA_NO', format='1J', array=np.array([1, 2])),
        fits.Column(name='TSYS_1', format='8E', array=np.full((2, 8), 40.0, 'f4'))], name='SYSTEM_TEMPERATURE')
    gc = fits.BinTableHDU.from_columns([
        fits.Column(name='ANTENNA_NO', format='1J', array=np.array([1, 2])),
        fits.Column(name='TYPE_1', format='8J', array=np.full((2, 8), 2)),
        fits.Column(name='NTERM_1', format='8J', array=np.full((2, 8), 1)),
        fits.Column(name='SENS_1', format='8E', array=np.full((2, 8), 0.1)),
        fits.Column(name='GAIN_1', format='8E', array=np.ones((2, 8)))], name='GAIN_CURVE')
    fits.HDUList([fits.PrimaryHDU(), ag, tsys, gc]).writeto(os.path.join(run, 'VLBA_BB435O_bb435o_BIN0_SRC7_0_x.idifits'), overwrite=True)
    ctx = PipelineContext.load(run)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            prepwork.run(ctx)
        check(False, 'prepwork refuses without a key')
    except FileNotFoundError as e:
        check('_mpc.key' in str(e), 'prepwork refuses to proceed without the _mpc.key')
    import shutil
    shutil.copy(O, os.path.join(run, 'bb435o_mpc.key'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prepwork.run(ctx)
    out = buf.getvalue()
    check(os.path.exists(ctx.path('input/bb435o_mpc.key')) and not os.path.exists(os.path.join(run, 'bb435o_mpc.key')), 'prepwork stages the key')
    check(len(ctx.fields) == 82 and ctx.is_science('1727-29A') and ctx.is_calibrator('NRAO530') and ctx.role('nothing') is None, 'prepwork sets ctx.fields; lookups work')
    check('warning: key file' not in out and '53 science' in out, 'prepwork summary printed, no code mismatch warning')
    import json as _json
    st = _json.load(open(ctx.path('state.json')))
    check('fields' not in st['state'] and 'schedule_file' not in st['state'], 'state.json keeps the schedule path, not the table')
    ctx2 = PipelineContext.load(run)
    check(ctx2.fields is None and ctx2.field_info('P285p08')['pointing'] == '1953-015' and ctx2.fields is not None, 'schedule loads lazily from schedule.json on first lookup')
    # key for another session warns but proceeds
    text = re.sub(r"expcode\s*=\s*'[^']+'", "expcode  = 'BB435Q'", open(ctx.path('input/bb435o_mpc.key')).read())
    open(ctx.path('input/bb435o_mpc.key'), 'w').write(text)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prepwork.run(PipelineContext.load(run))
    check('warning: key file is for BB435Q' in buf.getvalue(), 'experiment code mismatch warns')

# --- CLI
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = schedule.main([O])
check(rc == 0 and '1727-29A' in buf.getvalue(), 'CLI summary works')

print('\nALL SCHEDULE CHECKS PASSED')
