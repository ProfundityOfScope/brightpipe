"""
Where a session directory keeps things. Every path here is relative to the
session directory; ``ctx.path()`` makes it absolute.
"""

import os

INPUT = 'input'       # idifits files and the sched key, staged by prepwork and never touched again
MS = 'ms'             # obs.ms and its flag versions (regenerable from input/)
CAL = 'cal'           # calibration tables
REPORTS = 'reports'   # json and text reports the steps write
PLOTS = 'plots'       # calibration diagnostics
LOGS = 'logs'         # one CASA log per run
SPLITS = 'splits'     # one MS per (field, subband); deletable once imaged
IMAGES = 'images'     # FITS, PNG and source lists per (field, subband)
CATALOG = 'catalog'   # the session's tables

RAW_MS = os.path.join(MS, 'obs_raw.ms')
SESSION_MS = os.path.join(MS, 'obs.ms')
SCHEDULE = os.path.join(REPORTS, 'schedule.json')
FLAG_REPORT = os.path.join(REPORTS, 'flagreport.json')


def caltable(name):
    """cal/cal.<name>"""
    return os.path.join(CAL, f'cal.{name}')


def report(filename):
    return os.path.join(REPORTS, filename)


def split_ms(field, subband):
    return os.path.join(SPLITS, f'{field}_{subband}.ms')


def image_prefix(field, subband):
    return os.path.join(IMAGES, f'{field}_{subband}')
