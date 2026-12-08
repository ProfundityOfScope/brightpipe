"""
Reading the measurement set: the table and metadata tools with a context
protocol, and the small lookups every step needs.
"""

import os
import shutil
from contextlib import contextmanager

import casatools as ctools

@contextmanager
def open_msmd(vis):
    """``with open_msmd(vis) as msmd:`` - casatools' msmetadata has no
    context protocol of its own; this closes it whatever happens."""
    msmd = ctools.msmetadata()
    msmd.open(vis)
    try:
        yield msmd
    finally:
        msmd.close()

@contextmanager
def open_table(path, nomodify=True):
    """``with open_table(path) as tb:`` - same for the table tool."""
    tb = ctools.table()
    tb.open(path, nomodify=nomodify)
    try:
        yield tb
    finally:
        tb.close()

def spw_ids(selection):
    """'0~3' -> [0, 1, 2, 3]; '4' -> [4]; '0,2' -> [0, 2]"""
    out = []
    for part in str(selection).split(','):
        if '~' in part:
            lo, hi = (int(x) for x in part.split('~'))
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return out

def drop_subtable(vis, name):
    """Remove subtable ``name`` from an MS: the keyword that points at it,
    then its directory. Returns False if the MS has no such subtable."""
    with open_table(vis, nomodify=False) as tb:
        if name not in tb.getkeywords():
            return False
        tb.removekeyword(name)
    path = os.path.join(vis, name)
    if os.path.isdir(path):
        shutil.rmtree(path)
    return True

def scan_info(vis):
    """scan -> {'field': name, 'ants': set of antenna ids} from the MS"""
    scans = {}
    with open_msmd(vis) as msmd:
        for s in msmd.scannumbers():
            field = msmd.namesforfields(msmd.fieldsforscan(s))[0]
            ants = set(int(a) for a in msmd.antennasforscan(s))
            scans[int(s)] = {'field': field, 'ants': ants}
    return scans


def scan_times(vis):
    """scan -> (start, end) in seconds from the MS"""
    times = {}
    with open_msmd(vis) as msmd:
        for s in msmd.scannumbers():
            t = msmd.timesforscan(s)
            times[int(s)] = (float(t.min()), float(t.max()))
    return times
