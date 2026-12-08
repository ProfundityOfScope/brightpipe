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

RAW_MS = os.path.join(MS, 'obs_raw.ms')
SESSION_MS = os.path.join(MS, 'obs.ms')
SCHEDULE = os.path.join(REPORTS, 'schedule.json')
FLAG_REPORT = os.path.join(REPORTS, 'flagreport.json')

AFTER_STEPS = ('association',)   # run by hand once the steps are done; numbered after them


def plot(name, step):
    """plots/<nn>_<name>.png, nn being the place of ``step`` in the run order"""
    order = list(ALL_STEPS) + list(AFTER_STEPS)
    return os.path.join(PLOTS, f'{order.index(step) + 1:02d}_{name}.png')


def caltable(name):
    """cal/cal.<name>"""
    return os.path.join(CAL, f'cal.{name}')


def report(filename):
    return os.path.join(REPORTS, filename)


def split_ms(field, subband):
    return os.path.join(SPLITS, f'{field}_{subband}.ms')


def image_prefix(field, subband):
    return os.path.join(IMAGES, f'{field}_{subband}')
