"""
Read-only inspection of FITS-IDI files.

Reports which calibration tables a file carries and what they cover, so a
hand-edited session (ANTAB gain curves, appended Tsys) can be checked at a
glance before import. Nothing here modifies a file, and nothing here needs
CASA; it only uses astropy.

Standalone use:  python -m brightpipe.idi file1.idifits [file2.idifits ...]

Each file gets a few lines and a last one, ``check:``, that says ok or what
prepwork would stop on.
"""

import os
import re
import sys
import json
import numpy as np

# VLBA_BB435A_bb435a_BIN0_SRC1_0_<date>.idifits
FILENAME_RE = re.compile(
    r'VLBA_(?P<session>[A-Za-z0-9]+)_[A-Za-z0-9]+_BIN(?P<bin>\d+)_SRC(?P<src>\d+)_',
    re.IGNORECASE)

BAD_TSYS = 999.0   # ANTAB/TSM fill value for a missing measurement is 999.9


def parse_filename(path):
    """Session code, correlator bin and phase-center index from the NRAO
    file name, or None if the name doesn't follow that pattern."""
    m = FILENAME_RE.search(os.path.basename(path))
    if not m:
        return None
    return {'session': m['session'].upper(),
            'bin': int(m['bin']),
            'src': int(m['src'])}


def _pol_columns(data, prefix):
    """Column names like TSYS_1, TSYS_2 present in a table"""
    return [c for c in data.columns.names if c.upper().startswith(prefix)]


def _flat(row_value):
    return np.atleast_1d(np.asarray(row_value, dtype=float)).ravel()


def _iso(jd):
    from astropy.time import Time
    return Time(jd, format='jd').iso[:19]


def visibility_rows(uv, ants):
    """Visibility rows per antenna name, from the BASELINE column of UV_DATA
    (256 times the first antenna plus the second). A pass over the file,
    about a second per GB."""
    base = np.asarray(uv.data['BASELINE']).astype(int)
    first = base // 256
    second = base % 256
    rows = {}
    for number, name in ants.items():
        rows[name] = int(((first == number) | (second == number)).sum())
    return rows


def inspect(path):
    """Summarize one FITS-IDI file as a JSON-serializable dict. Where an
    antenna has no Tsys or no gain-curve row, ``uv.rows_per_antenna`` says
    whether it has visibilities in the file at all."""
    from astropy.io import fits
    from astropy.time import Time

    report = {
        'file': os.path.basename(path),
        'name': parse_filename(path),
        'tables': [],
        'antennas': {},
        'sources': [],
        'flags': None,
        'uv': None,
        'tsys': None,
        'gain_curve': None,
        'phase_cal': False,
    }

    with fits.open(path, memmap=True) as hdul:
        report['tables'] = [h.name for h in hdul[1:]]
        names = set(report['tables'])

        # --- antennas and reference date
        ag = hdul['ARRAY_GEOMETRY']
        ants = {int(n): str(a).strip()
                for a, n in zip(ag.data['ANNAME'], ag.data['NOSTA'])}
        report['antennas'] = {str(k): v for k, v in sorted(ants.items())}
        rdate = ag.header.get('RDATE')
        jd0 = Time(rdate, scale='utc').jd if rdate else None
        report['rdate'] = rdate

        # --- source names (the schedule must explain each of them)
        if 'SOURCE' in names:
            source_names = []
            for s in hdul['SOURCE'].data['SOURCE']:
                source_names.append(str(s).strip())
            report['sources'] = sorted(set(source_names))

        # --- FLAG table: the online flags, per antenna and reason
        if 'FLAG' in names:
            d = hdul['FLAG'].data
            first_ant = np.asarray(d['ANTS']).reshape(len(d), -1)[:, 0]
            span = np.asarray(d['TIMERANG'], dtype=float).reshape(len(d), -1)
            per_ant = {}
            per_reason = {}
            for i in range(len(d)):
                name = ants.get(int(first_ant[i]), 'all')
                reason = str(d['REASON'][i]).strip()
                per_ant[name] = per_ant.get(name, 0) + 1
                per_reason[reason] = per_reason.get(reason, 0) + 1
            report['flags'] = {'rows': int(len(d)), 'antennas': per_ant, 'reasons': per_reason,
                               'seconds': float(((span[:, 1] - span[:, 0]) * 86400.0).sum())}

        # --- UV_DATA span from the first and last rows only (cheap on memmap)
        if 'UV_DATA' in names:
            uv = hdul['UV_DATA']
            n = int(uv.header['NAXIS2'])
            uvrep = {'rows': n}
            if n and jd0 is not None:
                first, last = uv.data[0], uv.data[-1]
                t0 = float(first['DATE'] + first['TIME'])
                t1 = float(last['DATE'] + last['TIME'])
                uvrep.update(start=_iso(t0), end=_iso(t1),
                             start_day=float(t0 - jd0),
                             end_day=float(t1 - jd0))
            report['uv'] = uvrep

        # --- SYSTEM_TEMPERATURE
        if 'SYSTEM_TEMPERATURE' in names:
            d = hdul['SYSTEM_TEMPERATURE'].data
            cols = _pol_columns(d, 'TSYS_')
            ant_no = np.asarray(d['ANTENNA_NO'])
            tday = np.asarray(d['TIME'], dtype=float)
            vals = np.concatenate(
                [np.asarray(d[c], dtype=float).reshape(len(d), -1)
                 for c in cols], axis=1) if cols else np.zeros((len(d), 0))

            per_ant = {}
            for no, name in ants.items():
                m = ant_no == no
                if not m.any():
                    continue
                v = vals[m]
                good = np.isfinite(v) & (v > 0) & (v < BAD_TSYS)
                entry = {
                    'rows': int(m.sum()),
                    'values': int(v.size),
                    'bad': int(v.size - good.sum()),
                    'start_day': float(tday[m].min()),
                    'end_day': float(tday[m].max()),
                }
                if good.any():
                    g = v[good]
                    entry.update(min=float(g.min()),
                                 median=float(np.median(g)),
                                 max=float(g.max()))
                per_ant[name] = entry
            report['tsys'] = {
                'columns': cols,
                'antennas': per_ant,
                'missing_antennas': [a for a in ants.values()
                                     if a not in per_ant],
            }
            if jd0 is not None and len(tday):
                report['tsys']['start'] = _iso(jd0 + tday.min())
                report['tsys']['end'] = _iso(jd0 + tday.max())

        # --- GAIN_CURVE
        if 'GAIN_CURVE' in names:
            d = hdul['GAIN_CURVE'].data
            pols = sorted({c.split('_')[-1] for c in _pol_columns(d, 'GAIN_')})
            per_ant = {}
            for row in d:
                name = ants.get(int(row['ANTENNA_NO']),
                                f'#{int(row["ANTENNA_NO"])}')
                entry = {}
                for p in pols:
                    entry[f'pol{p}'] = {
                        'type': _flat(row[f'TYPE_{p}']).astype(int).tolist()
                        if f'TYPE_{p}' in d.columns.names else None,
                        'nterm': _flat(row[f'NTERM_{p}']).astype(int).tolist()
                        if f'NTERM_{p}' in d.columns.names else None,
                        'sens': _flat(row[f'SENS_{p}']).tolist()
                        if f'SENS_{p}' in d.columns.names else None,
                        'gain': _flat(row[f'GAIN_{p}']).tolist(),
                    }
                per_ant[name] = entry
            report['gain_curve'] = {
                'pols': pols,
                'antennas': per_ant,
                'missing_antennas': [a for a in ants.values()
                                     if a not in per_ant],
            }

        report['phase_cal'] = 'PHASE-CAL' in names or 'PHASE_CAL' in names

        # --- an antenna without an entry: was it in this file's scans at all?
        lacking = []
        if report['tsys']:
            lacking += report['tsys']['missing_antennas']
            for name, entry in report['tsys']['antennas'].items():
                if 'min' not in entry:
                    lacking.append(name)
        if report['gain_curve']:
            lacking += report['gain_curve']['missing_antennas']
        if lacking and report['uv'] and 'BASELINE' in hdul['UV_DATA'].columns.names:
            report['uv']['rows_per_antenna'] = visibility_rows(hdul['UV_DATA'], ants)

    return report


def with_data(report, names):
    """The antennas named, each with what the file holds of it: 'MK (no
    visibilities in this file)' or 'MK (5040 visibility rows)'. The bare
    name when the file was not looked through."""
    rows = (report.get('uv') or {}).get('rows_per_antenna')
    said = []
    for name in names:
        if rows is None:
            said.append(name)
        elif rows.get(name, 0) == 0:
            said.append(f'{name} (no visibilities in this file)')
        else:
            said.append(f'{name} ({rows[name]} visibility rows)')
    return ', '.join(said)


def check_tables(report, tsys_missing_ok=()):
    """Problems that would break calibration later, from an inspect() report:
    missing SYSTEM_TEMPERATURE or GAIN_CURVE tables, antennas without Tsys or
    without a gain-curve row. Returns a list of strings (empty = fine).
    Antennas in ``tsys_missing_ok`` (scheduled but never observed) are not
    reported; the post-import schedule check still requires Tsys for every
    antenna that has data."""
    problems = []
    ok = {str(a).strip().upper() for a in tsys_missing_ok}
    ts = report.get('tsys')
    if ts is None:
        problems.append('no SYSTEM_TEMPERATURE table (append the Tsys ANTAB to the file by hand)')
    else:
        missing = [a for a in ts.get('missing_antennas', []) if a.upper() not in ok]
        nogood = [a for a, e in ts['antennas'].items() if 'min' not in e and a.upper() not in ok]
        if missing:
            problems.append(f'no Tsys for {with_data(report, missing)}')
        if nogood:
            problems.append(f'Tsys present but no usable values for {with_data(report, nogood)}')
    gc = report.get('gain_curve')
    if gc is None:
        problems.append('no GAIN_CURVE table (fixgains rewrites rows, it cannot create them)')
    else:
        missing = [a for a in gc.get('missing_antennas', []) if a.upper() not in ok]
        if missing:
            problems.append(f'no gain-curve row for {with_data(report, missing)}')
    return problems


def summary(report, tsys_missing_ok=()):
    """Human-readable few-line summary of an inspect() report, ending in
    the verdict of check_tables: ok, or what is wrong"""
    lines = [report['file']]
    nm = report['name']
    head = (f'session {nm["session"]} BIN{nm["bin"]} SRC{nm["src"]}'
            if nm else 'name: unrecognized pattern')
    lines.append(f'  {head}; {len(report["antennas"])} antennas; '
                 f'{len(report.get("sources", []))} sources; '
                 f'tables: {", ".join(report["tables"])}')

    uv = report['uv']
    if uv:
        span = (f', {uv["start"]} -> {uv["end"]}'
                if 'start' in uv else '')
        lines.append(f'  UV_DATA: {uv["rows"]} rows{span}')

    ts = report['tsys']
    if ts is None:
        lines.append('  SYSTEM_TEMPERATURE: MISSING')
    else:
        n_all = len(report['antennas'])
        n_has = len(ts['antennas'])
        goods = [a for a in ts['antennas'].values() if 'min' in a]
        rng = (f'Tsys {min(a["min"] for a in goods):.0f}-'
               f'{max(a["max"] for a in goods):.0f} K' if goods else 'no good values')
        bad = sum(a['bad'] for a in ts['antennas'].values())
        tot = sum(a['values'] for a in ts['antennas'].values())
        span = f', {ts["start"][11:16]} -> {ts["end"][11:16]}' if 'start' in ts else ''
        miss = (', missing: ' + with_data(report, ts['missing_antennas'])
                if ts['missing_antennas'] else '')
        lines.append(f'  SYSTEM_TEMPERATURE: {n_has}/{n_all} antennas{span}, '
                     f'{rng}, {bad} bad of {tot}{miss}')

    gc = report['gain_curve']
    if gc is None:
        lines.append('  GAIN_CURVE: MISSING')
    else:
        n_all = len(report['antennas'])
        n_has = len(gc['antennas'])
        p = f'pol{gc["pols"][0]}' if gc['pols'] else None
        dpfu = []
        for name, entry in gc['antennas'].items():
            s = entry.get(p, {}).get('sens') if p else None
            dpfu.append(f'{name}={s[0]:.3g}' if s else f'{name}=?')
        miss = (', missing: ' + with_data(report, gc['missing_antennas'])
                if gc['missing_antennas'] else '')
        lines.append(f'  GAIN_CURVE: {n_has}/{n_all} antennas{miss}; '
                     f'DPFU {" ".join(dpfu)}')

    lines.append(f'  PHASE-CAL: {"present" if report["phase_cal"] else "absent"}')
    fl = report.get('flags')
    if fl:
        reasons = ', '.join(f'{k} ({v})' for k, v in sorted(fl['reasons'].items(), key=lambda kv: -kv[1]))
        lines.append(f'  FLAG: {fl["rows"]} rows, {fl["seconds"] / 3600:.1f} antenna-hours; {reasons}')
    problems = check_tables(report, tsys_missing_ok)
    lines.append('  check: ' + ('; '.join(problems) if problems else 'ok'))
    return '\n'.join(lines)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = '--json' in args
    paths = [a for a in args if a != '--json']
    if not paths:
        print(__doc__)
        return 1
    reports = [inspect(p) for p in paths]
    if as_json:
        print(json.dumps(reports, indent=2))
    else:
        print('\n'.join(summary(r) for r in reports))
    return 0


if __name__ == '__main__':
    sys.exit(main())
