"""
Write the per-spw gain curves from the ANTAB into the MS GAIN_CURVE subtable.

Runs after importdata and before apriorical (gencal caltype='gc' reads the
subtable). The correlator wrote one DPFU per antenna for all bands; here each
(antenna, spw) row gets the ANTAB group whose frequency range contains the
spw centre, both polarization slots filled. Every row before and after is
printed and written to work/support/gaincurve.txt. This is the one sanctioned
table-tool write in the pipeline: a few hundred numbers, inspectable.
"""

REQUIRES = ('importdata',)   # steps that must be complete before this one runs

import os
import hashlib
import numpy as np
import casatools as ctools

from .. import gains

REPORT = 'work/support/gaincurve.txt'   # workdir-relative


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    antab = cfg.gain_antab or gains.PACKAGED_GAIN_FILE
    parsed = gains.parse_antab(antab)
    if not parsed['groups']:
        raise ValueError(f'{antab}: no GAIN groups found')

    tb = ctools.table()
    qa = ctools.quanta()

    tb.open(os.path.join(vis, 'ANTENNA'))
    try:
        names = list(tb.getcol('NAME'))
    finally:
        tb.close()
    tb.open(os.path.join(vis, 'SPECTRAL_WINDOW'))
    try:
        spw_mhz = [float(np.mean(tb.getcell('CHAN_FREQ', i))) / 1e6 for i in range(tb.nrows())]
    finally:
        tb.close()
    tb.open(os.path.join(vis, 'OBSERVATION'))
    try:
        t0 = float(tb.getcell('TIME_RANGE', 0)[0])
    finally:
        tb.close()
    obs_date = qa.time(qa.quantity(t0, 's'), form='ymd')[0][:10].replace('/', '-')
    if not gains.within_validity(parsed, obs_date):
        raise ValueError(f'{antab} is valid {parsed["valid"][0]} to {parsed["valid"][1]}; '
                         f'this session was observed {obs_date}. Point config.gain_antab '
                         f'at the right NRAO gain file.')
    # (antab is only ever printed by basename from here on)

    gc = os.path.join(vis, 'GAIN_CURVE')
    if not os.path.exists(gc):
        raise FileNotFoundError(f'{vis} has no GAIN_CURVE subtable; the idifits files '
                                f'must carry one (prepwork checks this)')
    tb.open(gc, nomodify=False)
    try:
        n = tb.nrows()
        ant = tb.getcol('ANTENNA_ID')
        spw = tb.getcol('SPECTRAL_WINDOW_ID')
        sens = tb.getcol('SENSITIVITY')          # (npol, nrow)
        gain = tb.getcol('GAIN')                 # (npol, npoly, nrow)
        npoly = tb.getcol('NUM_POLY')
        before_s, before_g = sens.copy(), gain.copy()
        rows = []
        for r in range(n):
            name = names[int(ant[r])]
            f_mhz = spw_mhz[int(spw[r])]
            g = gains.select(parsed['groups'], name, f_mhz)
            poly = list(g['poly'])
            if len(poly) > gain.shape[1]:
                raise ValueError(f'{name} spw {spw[r]}: ANTAB polynomial has {len(poly)} '
                                 f'terms but the GAIN column holds {gain.shape[1]}; '
                                 f'growing the column is not implemented')
            dp = list(g['dpfu'])[:sens.shape[0]]
            sens[:len(dp), r] = dp
            gain[:, :, r] = 0.0
            gain[:, :len(poly), r] = poly
            npoly[r] = len(poly)
            rows.append((name, int(spw[r]), f_mhz, r, before_s[0, r], dp[0], g['freq'],
                         before_g[0, :, r].tolist(), poly))
        tb.putcol('SENSITIVITY', sens)
        tb.putcol('GAIN', gain)
        tb.putcol('NUM_POLY', npoly)
    finally:
        tb.close()

    with open(antab, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:12]
    lines = [f'GAIN_CURVE of {os.path.basename(vis)} rewritten from '
             f'{os.path.basename(antab)} (sha256 {digest})',
             f'observed {obs_date}; ANTAB valid {parsed["valid"]}',
             f'{n} rows',
             f'{"ant":4} {"spw":>3} {"MHz":>8} {"row":>4} {"dpfu_before":>11} {"dpfu_after":>10}  antab_range       gain_before -> gain_after']
    changed = 0
    for name, s, f, r, b, a, rng, gb, ga in sorted(rows, key=lambda x: (x[0], x[1], x[3])):
        mark = '' if abs(b - a) < 5e-4 else '  *'
        changed += bool(mark)
        lines.append(f'{name:4} {s:3d} {f:8.1f} {r:4d} {b:11.4f} {a:10.4f}  {str(rng):17} '
                     f'{np.array2string(np.array(gb), precision=3)} -> {ga}{mark}')
    lines.append(f'{changed} of {n} rows changed DPFU (marked *)')
    report = '\n'.join(lines)
    with open(ctx.path(REPORT), 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    print(report)
    print(f'[fixgains] report -> {REPORT}')
    # identify the file without recording where it lives
    ctx.gain_antab_used = {'file': os.path.basename(antab), 'sha256': digest}
    ctx.save()
