import sys, types
sys.path.insert(0, sys.argv[1])
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)
from brightpipe import onlineflags as of


def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)


check(of.merge_windows([(0, 10), (5, 12), (20, 25)]) == [(0, 12), (20, 25)], 'overlapping windows merge')
check(of.merge_windows([(0, 10), (10.1, 12)], tol=0.125) == [(0, 12)], 'near-touching windows merge within tol')
check(of.merge_windows([]) == [], 'empty input')

spw_map = {'Syn 1 out of lock': '4~7', 'Syn 2 out of lock': '0~3'}
check(of.spw_for_reason('Antenna azimith error', spw_map) == '', 'az/el reasons map to all spws')
check(of.spw_for_reason('Syn 1 out of lock (L404)', spw_map) == '4~7', 'Syn 1 maps to the upper band')
check(of.spw_for_reason('SYN 2 OUT OF LOCK', spw_map) == '0~3', 'mapping is case-insensitive')
check(of.spw_for_reason('anything', None) == '', 'no mapping -> all spws')

# rows: (ant, centre, interval[, reason]); 0.25 s integrations -> pad 0.125
rows = [('PT', 100.0, 10.0, 'Antenna azimith error'),
        ('PT', 104.0, 10.0, 'Antenna elevation error'),      # overlaps -> merged
        ('PT', 500.0, 1000.0, 'Syn 1 out of lock (L404)'),  # band-specific, separate key
        ('BR', 30.0, 2.0, 'Antenna elevation error'),
        ('BR', 5000.0, 2.0, 'Antenna elevation error')]      # outside the MS span -> dropped
by = of.windows_by_antenna(rows, pad=0.125, tmin=0.0, tmax=1000.0, spw_map=spw_map)
check(set(by) == {('PT', ''), ('PT', '4~7'), ('BR', '')}, f'keys are (antenna, spw): {sorted(by)}')
check(by[('PT', '')] == [(94.875, 109.125)], f'PT az+el merged and padded: {by[("PT", "")]}')
check(by[('PT', '4~7')] == [(0.0, 1000.0)], 'LO window clipped to the MS span')
check(by[('BR', '')] == [(28.875, 31.125)], 'BR window padded by half an integration')

cmds = of.flag_commands(by, fmt_time=lambda t: f'T{t:g}')
check(len(cmds) == 3, f'one command per (antenna, spw): {len(cmds)}')
check(any("antenna='PT&&*'" in c and "spw='4~7'" in c and "timerange='T0~T1000'" in c for c in cmds), 'LO command carries spw and includes autocorrs')
check(all(c.startswith("mode='manual'") and c.endswith("reason='online'") for c in cmds), 'commands are flagdata list-mode lines')
check(not any("spw=" in c for c in cmds if "antenna='BR" in c), 'all-spw command has no spw selection')

many = {('FD', ''): [(float(i), float(i) + 0.5) for i in range(0, 200, 2)]}   # 100 windows
cmds = of.flag_commands(many, fmt_time=lambda t: f'{t:g}', per_command=40)
check(len(cmds) == 3 and cmds[0].count('~') == 40 and cmds[-1].count('~') == 20, 'windows are batched 40 per command')

print('\nALL ONLINE-FLAG CHECKS PASSED')
