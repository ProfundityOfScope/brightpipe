"""
Gain curves from an ANTAB file, for writing into the MS GAIN_CURVE subtable.

NRAO's VLBA gain files hold, per antenna, one ``GAIN`` group per frequency
range::

    GAIN BR ALTAZ DPFU= 0.102, 0.110 FREQ= 3900., 5999.9
    POLY=1.00000 /

The correlator (and casavlbitools' append_gc) write a single DPFU for all
bands, so after import the MS has the wrong value in half the spws. The
``fixgains`` step picks, for each (antenna, spw), the group whose FREQ range
contains the spw's centre frequency and writes its DPFU and polynomial into
every matching GAIN_CURVE row. This module is the CASA-free part: parsing
and selection.
"""

from __future__ import annotations

import os
import re

PACKAGED_GAIN_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                  'data', 'VLBA_7GHZ_GAINS.ANTAB')

_DATE_RE = re.compile(r'Date Range:\s*(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})', re.I)
_NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'   # NRAO writes '3900.'


def _numbers(text):
    return [float(x) for x in re.findall(_NUM, text)]


def parse_antab(path):
    """Return ``{'valid': (start, end) or None, 'groups': {ANT: [group, ...]}}``.
    Each group: ``{'ant', 'mount', 'dpfu': (R, L), 'freq': (lo, hi) in MHz or
    None, 'poly': [c0, c1, ...]}``. Comments (``!``) are skipped; a group ends
    at a ``/``."""
    valid = None
    groups = {}
    buf = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('!'):
                m = _DATE_RE.search(line)
                if m:
                    valid = (m.group(1), m.group(2))
                continue
            buf.append(line.rstrip('/').strip())
            if line.endswith('/'):
                text = ' '.join(buf)
                buf = []
                if not text:
                    continue
                g = _parse_group(text)
                if g:
                    groups.setdefault(g['ant'], []).append(g)
    return {'valid': valid, 'groups': groups}


def _parse_group(text):
    m = re.match(r'GAIN\s+(\S+)\s+(.*)$', text, re.I | re.S)
    if not m:
        return None            # TSYS or other blocks are not our business
    ant, rest = m.group(1).upper(), m.group(2)
    mount = 'ALTAZ'
    for kw in ('ALTAZ', 'EQUAT', 'ELEV', 'GCNRAO'):
        if re.search(rf'\b{kw}\b', rest, re.I):
            mount = kw
            break
    dpfu = freq = None
    poly = [1.0]
    md = re.search(r'DPFU\s*=\s*(' + _NUM + r'(?:\s*,\s*' + _NUM + r')?)', rest, re.I)
    if md:
        vals = _numbers(md.group(1))
        dpfu = (vals[0], vals[1] if len(vals) > 1 else vals[0])
    mf = re.search(r'FREQ\s*=\s*(' + _NUM + r'\s*,\s*' + _NUM + r')', rest, re.I)
    if mf:
        lo, hi = _numbers(mf.group(1))
        freq = (min(lo, hi), max(lo, hi))
    mp = re.search(r'POLY\s*=\s*((?:' + _NUM + r'\s*,?\s*)+)', rest, re.I)
    if mp:
        poly = _numbers(mp.group(1))
    if dpfu is None:
        raise ValueError(f'GAIN group for {ant} has no DPFU: {text!r}')
    return {'ant': ant, 'mount': mount, 'dpfu': dpfu, 'freq': freq, 'poly': poly}


def select(groups, antenna, freq_mhz):
    """The GAIN group of ``antenna`` whose FREQ range contains ``freq_mhz``.
    A group without a FREQ range matches any frequency. Raises if none."""
    cands = groups.get(str(antenna).strip().upper())
    if not cands:
        raise KeyError(f'no GAIN group for antenna {antenna!r} in the ANTAB')
    for g in cands:
        if g['freq'] is None or g['freq'][0] <= freq_mhz <= g['freq'][1]:
            return g
    ranges = [g['freq'] for g in cands]
    raise KeyError(f'no GAIN group for {antenna} covers {freq_mhz:.1f} MHz; ranges {ranges}')


def within_validity(parsed, iso_date):
    """True if ``iso_date`` ('YYYY-MM-DD') is inside the file's Date Range,
    or the file states none."""
    if not parsed.get('valid'):
        return True
    a, b = parsed['valid']
    return a <= iso_date[:10] <= b
