"""
Perform the global fringe-fit across all calibrator sources

This bit just does the global fringefit, using the best refant from the
prevous step as the primary choice, with the other continental antennas as
fallbacks. Here I'm selecting solint='inf' because the calibrator scans are
all quite short and some of the calibrators are quite pitiful.
"""

import casatools as ctools
import casatasks as ctasks

from .. import helpers
from ..context import CalTable

GFF_FILE = 'work/calibration/cal.gff'   # workdir-relative


def refant_priority(chosen, present, fallback):
    """Chosen refant first, then the fallback list (in its order) restricted
    to antennas present in the MS. Returned as a fringefit refant string."""
    rest = [a for a in fallback if a in present and a != chosen]
    return ','.join([chosen] + rest)


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    gff = ctx.path(GFF_FILE)

    # pick out calibrator fields
    msmd = ctools.msmetadata()
    msmd.open(vis)
    try:
        field_names = msmd.fieldnames()
        present_antennas = msmd.antennanames()
    finally:
        msmd.close()
    cal_names = ','.join(f for f in field_names
                         if not cfg.is_science_field(f))

    ants_str = refant_priority(ctx.refant, present_antennas, cfg.fallback_ants)

    # Global fringefit, both subbands
    ctasks.rmtables(gff)
    ctasks.fringefit(
        vis=vis,
        caltable=gff,
        field=cal_names,
        solint='inf',  # Some fine-tuning could be done here obviously
        refant=ants_str,
        minsnr=cfg.gff_minsnr,
        zerorates=False,
        globalsolve=True,
        parang=True,
        **ctx.apply_args()
    )

    ctx.register(CalTable(GFF_FILE, 'linear', [], 'gff'))
    ctx.save()

    helpers.probe_cal_flags(ctx, 'fringefitting')
