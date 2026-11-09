"""
Perform the global fringe-fit across all calibrator sources

This bit just does the global fringefit, using the best refant from the
prevous step as the primary choice, with the other continental antennas as
fallbacks. Here I'm selecting solint='inf' because the calibrator scans are
all quite short and some of the calibrators are quite pitiful.

Method, settled on BB435O (2026-11-09) after trying each piece alone and in
combination:

* One solve per subband with ``combine='spw'``, never across the gap between
  the two bands (different synthesizers, and the ionospheric delay differs
  by (7.8/4.4)^2). The four spws of a subband act as one 512 MHz band, which
  doubles the FFT-stage SNR of a real fringe and leaves a noise peak where it
  was. The table is registered with a spwmap pointing every spw at its
  subband's first spw, where fringefit writes the combined solution.
* Bounded search: delays within DELAY_WINDOW_NS of the a-priori (SBD)
  values, rates within RATE_WINDOW_PS. With 2 s integrations the rate is
  only defined modulo 0.5 Hz of fringe rate, and an unbounded search returns
  aliases of zero (65-136 ps/s) that sometimes differ between antennas in
  the same interval. Real relative rates here are below 1 ps/s.
* Applied downstream with ``interp='nearest'``: a failed solution then costs
  the data on its own side of the neighbouring good one, instead of both
  sides as linear interpolation does.

On O this took the flagged fraction after the probe from 46% (per-spw,
linear, unbounded) to 33%, and the median science scan from 37% to 9%.
"""

REQUIRES = ('calibratorsearch',)   # steps that must be complete before this one runs

import os
import casatasks as ctasks

from .. import helpers, plots
from ..context import CalTable

GFF_FILE = 'work/calibration/cal.gff'   # workdir-relative
GFF_INTERP = 'nearest'                  # how the table is applied downstream
DELAY_WINDOW_NS = [-20.0, 20.0]         # fringefit takes the delay window in ns
RATE_WINDOW_PS = [-20.0, 20.0]          # ps/s here; fringefit wants s/s, see search_windows


def refant_priority(chosen, present, fallback):
    """Chosen refant first, then the fallback list (in its order) restricted
    to antennas present in the MS. Returned as a fringefit refant string."""
    rest = [a for a in fallback if a in present and a != chosen]
    return ','.join([chosen] + rest)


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


def subband_spwmap(subbands, nspw):
    """spwmap for a table solved with combine='spw' per subband: every spw
    points at the first spw of its subband (where fringefit writes the
    combined solution); spws outside any subband map to themselves."""
    spwmap = list(range(nspw))
    for sel in subbands.values():
        ids = spw_ids(sel)
        for i in ids:
            spwmap[i] = min(ids)
    return spwmap


def search_windows():
    """fringefit's delaywindow and ratewindow arguments: the delay window in
    ns as written, the rate window converted from ps/s to the s/s CASA
    expects (a bare [-20, 20] there would be 20 s/s, i.e. no constraint)."""
    return {'delaywindow': list(DELAY_WINDOW_NS),
            'ratewindow': [r * 1e-12 for r in RATE_WINDOW_PS]}


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    gff = ctx.path(GFF_FILE)

    # pick out calibrator fields
    with helpers.open_msmd(vis) as msmd:
        field_names = msmd.fieldnames()
        present_antennas = msmd.antennanames()
        nspw = msmd.nspw()
    cal_names = ','.join(f for f in field_names if ctx.is_calibrator(f))

    ants_str = refant_priority(ctx.refant, present_antennas, cfg.fallback_ants)

    # A rerun from this step still has the previous GFF registered: never
    # pre-apply it to its own solve.
    common = dict(
        vis=vis,
        caltable=gff,
        field=cal_names,
        solint='inf',  # Some fine-tuning could be done here obviously
        refant=ants_str,
        minsnr=cfg.gff_minsnr,
        zerorates=False,
        globalsolve=True,
        parang=True,
        **search_windows(),
        **ctx.apply_args(exclude=('gff',))
    )

    # One solve per subband, its spws as a single band; the second subband
    # appends to the table the first one created.
    ctasks.rmtables(gff)
    for sb, spw in cfg.subbands.items():
        print(f'[gff] subband {sb} (spw {spw}), combine=spw')
        ctasks.fringefit(spw=spw, combine='spw', append=os.path.exists(gff), **common)

    ctx.register(CalTable(GFF_FILE, GFF_INTERP, subband_spwmap(cfg.subbands, nspw), 'gff'))
    ctx.save()

    helpers.probe_cal_flags(ctx, 'fringefitting')
    plots.make_all(ctx, which=['gff', 'gff_matrix', 'flags_by_scan', 'flags_by_stage'],
                   flag_stage='fringefitting')
