"""
Apply the correlator's online flags (the FLAG_CMD subtable importfitsidi
fills from the FITS-IDI FLAG table) to a raw MS in one pass.

importfitsidi stores these flags but never applies them; flagcmd in table
mode would, one agent per row, which on a 0.25 s / 2048-channel MS is hours
per file. Here the rows are turned into per-antenna time windows, padded by
half an integration so every sample whose timestamp falls inside is caught,
merged, and packed into a few dozen flagdata list-mode commands that run in
a single pass. Autocorrelations are included (``antenna='X&&*'``) because
accor uses them. Rows whose REASON matches a key of the configured
``online_flag_spw`` mapping (LO-lock messages such as ``Syn 1 out of lock``)
get an ``spw=`` selection; everything else applies to all spws, as written.

Only flagdata touches the FLAG column. The one table-tool write is
``FLAG_CMD.APPLIED``, bookkeeping so flagcmd/listobs show the rows as used.

The pure-python pieces (``merge_windows``, ``windows_by_antenna``,
``flag_commands``, ``spw_for_reason``) need no CASA and are unit-tested.
"""

from __future__ import annotations

import os
import re
import time

import numpy as np

RANGES_PER_COMMAND = 40     # keep each flagdata command's selection modest
ALL_SPW = ''                # flagdata selection meaning "every spw"


# ----------------------------------------------------------------------
# pure python
def merge_windows(windows, tol=0.0):
    """Merge overlapping or near-touching (start, end) windows. Sorted in,
    sorted out."""
    out = []
    for s, e in sorted(windows):
        if out and s <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(w) for w in out]


def spw_for_reason(reason, mapping):
    """spw selection for a FLAG_CMD reason: the value of the first mapping
    key found in the reason (case-insensitive substring), else '' (all)."""
    low = (reason or '').lower()
    for key, spw in (mapping or {}).items():
        if key.lower() in low:
            return spw
    return ALL_SPW


def windows_by_antenna(rows, pad, tmin, tmax, spw_map=None):
    """rows: iterable of (antenna_name, time_center, interval[, reason]).
    Returns {(antenna, spw): [(start, end), ...]} padded by ``pad`` seconds
    each side, clipped to [tmin, tmax], merged. ``spw`` is '' unless the
    reason matched ``spw_map``."""
    per = {}
    for row in rows:
        ant, t, dt = row[0], float(row[1]), float(row[2])
        reason = row[3] if len(row) > 3 else ''
        s, e = t - dt / 2 - pad, t + dt / 2 + pad
        if e < tmin or s > tmax:
            continue                      # this MS does not cover that time
        key = (ant, spw_for_reason(reason, spw_map))
        per.setdefault(key, []).append((max(s, tmin), min(e, tmax)))
    return {k: merge_windows(w, tol=pad) for k, w in per.items()}


def flag_commands(by_key, fmt_time, per_command=RANGES_PER_COMMAND):
    """flagdata list-mode command strings, one antenna (and spw selection)
    per command, ``per_command`` time ranges each."""
    cmds = []
    for ant, spw in sorted(by_key):
        w = by_key[(ant, spw)]
        for i in range(0, len(w), per_command):
            rng = ','.join(f'{fmt_time(s)}~{fmt_time(e)}' for s, e in w[i:i + per_command])
            sel = f"mode='manual' antenna='{ant}&&*' timerange='{rng}'"
            if spw:
                sel += f" spw='{spw}'"
            cmds.append(sel + " reason='online'")
    return cmds


# ----------------------------------------------------------------------
# CASA
def read_flag_cmd(vis):
    """Antenna names, MS time span, integration time, and the FLAG_CMD rows
    as (antenna_name, time, interval, reason)."""
    import casatools as ct
    tb = ct.table()
    tb.open(os.path.join(vis, 'ANTENNA'))
    try:
        names = list(tb.getcol('NAME'))
    finally:
        tb.close()
    tb.open(vis)
    try:
        t = tb.getcol('TIME')
        dt = float(np.median(tb.getcol('INTERVAL')[:200000]))
    finally:
        tb.close()
    tmin, tmax = float(t.min()), float(t.max())

    rows = []
    tb.open(os.path.join(vis, 'FLAG_CMD'))
    try:
        if tb.nrows():
            cmd = tb.getcol('COMMAND')
            tt = tb.getcol('TIME')
            ii = tb.getcol('INTERVAL')
            rs = tb.getcol('REASON')
            for c, t0, i0, r in zip(cmd, tt, ii, rs):
                m = re.search(r"antenna='(\d+)'", c)
                if not m:
                    continue
                rows.append((names[int(m.group(1))], float(t0), float(i0), str(r)))
    finally:
        tb.close()
    return names, tmin, tmax, dt, rows


def _fmt_time_factory():
    import casatools as ct
    qa = ct.quanta()

    def fmt(t):
        # MS TIME is seconds (MJD*86400); timerange wants YYYY/MM/DD/hh:mm:ss.sss
        return qa.time(qa.quantity(t, 's'), form='ymd', prec=9)[0]
    return fmt


def mark_applied(vis):
    """Set FLAG_CMD.APPLIED = True on every row (bookkeeping only)."""
    import casatools as ct
    tb = ct.table()
    tb.open(os.path.join(vis, 'FLAG_CMD'), nomodify=False)
    try:
        n = tb.nrows()
        if n:
            tb.putcol('APPLIED', np.ones(n, dtype=bool))
    finally:
        tb.close()


def apply(vis, listfile, spw_map=None, log=print):
    """Build the merged-window list from this MS's own FLAG_CMD, write it to
    ``listfile``, run one flagdata(mode='list') with flagbackup=False, mark
    the rows applied. Returns a dict of counts and timings."""
    import casatasks as ctasks
    names, tmin, tmax, dt, rows = read_flag_cmd(vis)
    fmt = _fmt_time_factory()
    by_key = windows_by_antenna(rows, pad=dt / 2, tmin=tmin - dt, tmax=tmax + dt, spw_map=spw_map)
    cmds = flag_commands(by_key, fmt)

    lo_rows = [r for r in rows if spw_for_reason(r[3], spw_map)]
    for ant, t0, i0, reason in lo_rows:
        log(f'[onlineflags] {ant} {fmt(t0 - i0 / 2)} -> {fmt(t0 + i0 / 2)} ({i0:.0f} s) '
            f'{reason!r} -> spw {spw_for_reason(reason, spw_map)!r}')
    reasons = sorted({r[3] for r in rows})
    n_win = sum(len(w) for w in by_key.values())
    log(f'[onlineflags] {os.path.basename(vis)}: {len(rows)} FLAG_CMD rows, reasons {reasons} '
        f'-> {n_win} windows -> {len(cmds)} commands (integration {dt:.3f} s, pad {dt / 2:.3f} s)')

    os.makedirs(os.path.dirname(listfile) or '.', exist_ok=True)
    with open(listfile, 'w', encoding='utf-8') as f:
        f.write('\n'.join(cmds) + ('\n' if cmds else ''))

    t0 = time.time()
    if cmds:
        ctasks.flagdata(vis=vis, mode='list', inpfile=listfile, flagbackup=False)
        mark_applied(vis)
    return {'rows': len(rows), 'windows': n_win, 'commands': len(cmds),
            'lo_rows': len(lo_rows), 'seconds': time.time() - t0,
            'integration_s': dt, 'listfile': listfile}
