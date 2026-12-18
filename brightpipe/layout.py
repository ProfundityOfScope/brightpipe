"""
Where a session directory keeps things. Every path here is relative to the
session directory; ``ctx.path()`` makes it absolute.
"""

import os

from .config import ALL_STEPS

INPUT = 'input'       # idifits files and the sched key, staged by prepwork and never touched again
MS = 'ms'             # obs.ms and its flag versions (regenerable from input/)
CAL = 'cal'           # calibration tables
REPORTS = 'reports'   # json and text reports the steps write
PLOTS = 'plots'       # diagnostics, each named <nn>_<plot>.png after the step that first makes it
LOGS = 'logs'         # one CASA log per run
SPLITS = 'splits'     # one MS per (field, subband); deletable once imaged
IMAGES = 'images'     # FITS, PNG and source lists per (field, subband)
CATALOG = 'catalog'   # the session's tables

# The two subbands and the spws of each: every split, image and catalog
# column is named after them.
SUBBANDS = {'lower': '0~3', 'upper': '4~7'}

RAW_MS = os.path.join(MS, 'obs_raw.ms')
SESSION_MS = os.path.join(MS, 'obs.ms')
SCHEDULE = os.path.join(REPORTS, 'schedule.json')
SPLIT_REPORT = os.path.join(REPORTS, 'splits.json')  # what applysplit and imaging measured, split by split
FLAG_REPORT = os.path.join(REPORTS, 'flagreport.json')


BANNER_BYTES = 50000      # the log CASA opens at import holds only its banner, well under this


def send_casa_log(path):
    """Point the CASA log at ``path`` and remove the one CASA opened in the
    current folder when it was imported, which holds only its banner.
    False without CASA."""
    try:
        from casatasks import casalog
    except ImportError:          # the CASA-free checks
        return False
    opened = casalog.logfile()
    casalog.setlogfile(path)
    if opened and os.path.exists(opened) and os.path.getsize(opened) < BANNER_BYTES:
        os.remove(opened)
    return True


def plot(name, step):
    """plots/<nn>_<name>.png, nn being the place of ``step`` in the run order"""
    return os.path.join(PLOTS, f'{ALL_STEPS.index(step) + 1:02d}_{name}.png')


def caltable(name):
    """cal/cal.<name>"""
    return os.path.join(CAL, f'cal.{name}')


def report(filename):
    return os.path.join(REPORTS, filename)


def split_ms(field, subband):
    return os.path.join(SPLITS, f'{field}_{subband}.ms')


def image_prefix(field, subband):
    return os.path.join(IMAGES, f'{field}_{subband}')


def uv_file(field, subband):
    """The uv points of a split, kept for the shortlist's coverage panel"""
    return image_prefix(field, subband) + '_uv.npz'
