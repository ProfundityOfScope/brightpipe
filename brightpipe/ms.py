"""
Reading the measurement set: the table, metadata and image tools with a
context protocol, and the small lookups every step needs. Every table and
image in the package is opened through these. casatools is imported when a
tool is opened, so the module itself loads without CASA.
"""

import os
import shutil
from contextlib import contextmanager

LIGHT_M_S = 299792458.0      # the speed of light


@contextmanager
def open_msmd(vis):
    """``with open_msmd(vis) as msmd:`` - casatools' msmetadata has no
    context protocol of its own; this closes it whatever happens."""
    import casatools
    msmd = casatools.msmetadata()
    msmd.open(vis)
    try:
        yield msmd
    finally:
        msmd.close()


@contextmanager
def open_table(path, nomodify=True):
    """``with open_table(path) as tb:`` - same for the table tool."""
    import casatools
    tb = casatools.table()
    tb.open(path, nomodify=nomodify)
    try:
        yield tb
    finally:
        tb.close()


@contextmanager
def open_image(path):
    """``with open_image(path) as ia:`` - same for the image tool."""
    import casatools
    ia = casatools.image()
    ia.open(path)
    try:
        yield ia
    finally:
        ia.close()


def column(path, name):
    """One whole column of a table"""
    with open_table(path) as tb:
        return tb.getcol(name)


def phase_center_deg(msmd, field_id):
    """(ra, dec) of a field's phase center in degrees, ra from 0 to 360"""
    import casatools
    qa = casatools.quanta()
    pc = msmd.phasecenter(field_id)
    return float(qa.convert(pc['m0'], 'deg')['value'] % 360), float(qa.convert(pc['m1'], 'deg')['value'])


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
