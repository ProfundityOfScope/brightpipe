"""A point source fitted to the visibilities of one split with CASA's
uvmodelfit task. The task prints its answer and returns nothing, so it is
asked to write the fitted component to a component list (its outfile), and
the flux and position are read back from that. The component list holds no
errors. The task adds model and corrected columns to the MS it is given, so
it runs on a copy that is removed afterward."""
import os
import shutil
import tempfile
import numpy as np

NITER = 6   # iterations of the fit; on BB435A every fit had settled by the third


def fit_point(vis, ra, dec, flux, east_mas, north_mas, free=True, workdir=None):
    """(flux in Jy, east in mas, north in mas) of a point source fitted to a
    split, starting from the given flux and offset from the phase center
    (``ra``, ``dec`` in degrees). With free False the position is held. The
    copy of the split is made in ``workdir``. None when the fit fails."""
    from casatasks import uvmodelfit
    from casatools import componentlist
    folder = tempfile.mkdtemp(prefix='uvfit_', dir=workdir)
    copy = os.path.join(folder, os.path.basename(vis))
    fitted = os.path.join(folder, 'fit.cl')
    try:
        shutil.copytree(vis, copy)
        uvmodelfit(vis=copy, niter=NITER, comptype='P', sourcepar=[flux, east_mas / 1e3, north_mas / 1e3],
                   varypar=[True, free, free], outfile=fitted)
        if not os.path.exists(fitted):
            return None
        cl = componentlist()
        cl.open(fitted)
        try:
            flux = float(cl.getfluxvalue(0)[0])
            direction = cl.getrefdir(0)
        finally:
            cl.done()
    except RuntimeError:
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    # the component has a sky position; back to offsets from the phase center
    fit_ra = np.degrees(direction['m0']['value'])
    fit_dec = np.degrees(direction['m1']['value'])
    step = (fit_ra - ra + 180.0) % 360.0 - 180.0
    east = step * np.cos(np.radians(dec)) * 3.6e6
    north = (fit_dec - dec) * 3.6e6
    return flux, float(east), float(north)
