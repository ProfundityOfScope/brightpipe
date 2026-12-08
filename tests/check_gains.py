import os, sys, types, tempfile
sys.path.insert(0, sys.argv[1])
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)
from brightpipe import gains
from brightpipe.steps import fixgains  # imports under the stubs


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)


p = gains.parse_antab(gains.PACKAGED_GAIN_FILE)
check(p['valid'] == ('2020-02-11', '2023-04-05'), f"validity parsed: {p['valid']}")
check(sorted(p['groups']) == ['BR', 'FD', 'HN', 'KP', 'LA', 'MK', 'NL', 'OV', 'PT', 'SC'], 'ten antennas')
check(all(len(g) == 2 for g in p['groups'].values()), 'two groups per antenna')
la = p['groups']['LA']
check(la[0]['freq'] == (3900.0, 5999.9) and la[0]['dpfu'] == (0.194, 0.217) and la[0]['poly'] == [1.0] and la[0]['mount'] == 'ALTAZ', f'LA low group: {la[0]}')
check(la[1]['freq'] == (6000.0, 8000.0) and la[1]['dpfu'] == (0.092, 0.097), f'LA high group: {la[1]}')
check(gains.select(p['groups'], 'la', 4175.97)['dpfu'][0] == 0.194 and gains.select(p['groups'], 'LA', 7439.97)['dpfu'][0] == 0.092, 'selection by spw center frequency, case-insensitive antenna')
check(gains.select(p['groups'], 'PT', 7823.97)['dpfu'] == (0.040, 0.038), 'PT upper band is the small value')
try:
    gains.select(p['groups'], 'PT', 9000.0); check(False, 'out-of-range frequency raises')
except KeyError as e:
    check('9000' in str(e), 'out-of-range frequency raises naming it')
try:
    gains.select(p['groups'], 'KX', 4500.0); check(False, 'unknown antenna raises')
except KeyError:
    check(True, 'unknown antenna raises')
check(gains.within_validity(p, '2022-09-23') and gains.within_validity(p, '2023-01-11') and not gains.within_validity(p, '2023-05-01'), 'validity window check (O, S in; later out)')

with tempfile.TemporaryDirectory() as tmp:
    k = os.path.join(tmp, 'x.antab')
    open(k, 'w').write("! no date range\nGAIN XX ELEV DPFU=0.05 FREQ=1000,2000 POLY=0.9, 0.001, -1e-5 /\nTSYS XX FT=1.0 INDEX='R1' /\n1 00:00.0 30\n/\nGAIN YY EQUAT DPFU= 0.07, 0.08\nPOLY=1.0 /\n")
    q = gains.parse_antab(k)
    check(q['valid'] is None and gains.within_validity(q, '2099-01-01'), 'no date range means always valid')
    xx = q['groups']['XX'][0]
    check(xx['dpfu'] == (0.05, 0.05) and xx['mount'] == 'ELEV' and xx['poly'] == [0.9, 0.001, -1e-5], f'single DPFU, ELEV, 3-term poly: {xx}')
    yy = q['groups']['YY'][0]
    check(yy['freq'] is None and gains.select(q['groups'], 'YY', 12345.0) is yy and yy['mount'] == 'EQUAT', 'group without FREQ matches any frequency; multi-line group')
    check(len(q['groups']) == 2, 'TSYS blocks ignored')

print('\nALL GAINS CHECKS PASSED')
