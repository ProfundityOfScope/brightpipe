"""Shared look of the diagnostic plots: the colors, the Agg backend, the time axes."""

import numpy as np

from ..classes import DUAL, SINGLE, CANDIDATE

# Okabe-Ito: eight colorblind-safe hues, one per spw, assigned in fixed order
SPW_COLORS = ['#0072B2', '#56B4E9', '#009E73', '#CC79A7',
              '#D55E00', '#E69F00', '#F0E442', '#000000']
LOWER, UPPER = '#0072B2', '#D55E00'     # the two subbands, and nothing else
SUBBAND_COLORS = {'lower': LOWER, 'upper': UPPER}
FLAGGED = '#9e9e9e'
# Only the shortlist is laid out for the page; every other figure is for the
# screen. Text on a page, and on the image panels the shortlist shares with the
# detections sheet, is TEXT_FLOOR_PT or larger; PRINT_WIDTH_IN is the width a
# figure lifted into a paper would be given.
PRINT_WIDTH_IN = 7.0
TEXT_FLOOR_PT = 6.0
INK = '#1a1a1a'            # outlines, and marks whose color carries no meaning
QUIET = '0.55'             # a field with nothing found, where the color is not its subband
CALIBRATOR = '#E69F00'     # a calibrator's scan or name among science ones


def class_fill(kind, color):
    """How a marker's fill carries a class, the same on every plot: full for
    a Dual-Band Detection, half for a Single-Band Detection, white for a
    Single-Band Candidate. Marker keywords, or None for any other class."""
    if kind == DUAL:
        return {'mfc': color}
    if kind == SINGLE:
        return {'mfc': color, 'fillstyle': 'left', 'markerfacecoloralt': 'white'}
    if kind == CANDIDATE:
        return {'mfc': 'white'}
    return None


def mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.25,
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def hours(t, t0):
    return (np.asarray(t, float) - t0) / 3600.0


def gapped(x, y, max_gap_h=5.0 / 60):
    """Insert NaNs where consecutive x are further apart than max_gap_h, so
    a line is not drawn across times with no solutions."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    o = np.argsort(x)
    x, y = x[o], y[o]
    gaps = np.where(np.diff(x) > max_gap_h)[0]
    if gaps.size == 0:
        return x, y
    xs, ys = [], []
    last = 0
    for g in gaps:
        xs.extend(x[last:g + 1])
        ys.extend(y[last:g + 1])
        xs.append(np.nan)
        ys.append(np.nan)
        last = g + 1
    xs.extend(x[last:])
    ys.extend(y[last:])
    return np.array(xs), np.array(ys)


def ut_label(t0):
    import casatools
    qa = casatools.quanta()
    s = qa.time(qa.quantity(float(t0), 's'), form='ymd')[0]
    return f'hours since {s} UT'


# ----------------------------------------------------------------------
# calibrated visibilities, from the split MSs (cross-correlations, corrected data as DATA)

def ant_color(i):
    return SPW_COLORS[i % 8]
