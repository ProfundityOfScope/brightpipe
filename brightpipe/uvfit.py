"""A point source fitted to the visibilities of one split: the fit of CASA's
uvmodelfit task, called through the calibrater tool the task wraps, because
the task prints its answer and returns nothing. The fit adds model and
corrected columns to what it is given, so it runs on a copy that is removed
afterward."""
import os
import shutil
import tempfile

NITER = 6   # iterations of the fit; on BB435A every fit had settled by the third


def fit_point(vis, flux, east_mas, north_mas, free=True):
    """(flux in Jy, east in mas, north in mas) of a point source fitted to a
    split, starting from the given flux and offset from the phase center.
    With free False the position is held. None when the fit fails."""
    from casatools import calibrater
    folder = tempfile.mkdtemp(prefix='uvfit_')
    copy = os.path.join(folder, os.path.basename(vis))
    try:
        shutil.copytree(vis, copy)
        cb = calibrater()
        cb.setvi(old=True, quiet=True)      # as the task does: the fit only exists on the old iterator
        cb.open(copy)
        try:
            got = cb.modelfit(niter=NITER, compshape='P', par=[flux, east_mas / 1e3, north_mas / 1e3],
                              vary=[True, free, free], file='')
        finally:
            cb.close()
    except RuntimeError:
        return None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if got is None or len(got) != 3:
        return None
    return float(got[0]), float(got[1]) * 1e3, float(got[2]) * 1e3
