"""The classes the source of a science field can carry in the catalog (a field
without one carries none or no data), in the order the detections sheet
shows them. The thresholds are in steps/imaging.py and
steps/catalog.py."""

DUAL = 'Dual-Band Detection'          # the threshold in one band, and the other band counted inside the match ellipse
SINGLE = 'Single-Band Detection'      # the threshold in one band only, above the noise ceiling
CANDIDATE = 'Single-Band Candidate'   # the threshold in one band only, not above the noise ceiling
                                      # (the deepest negative pixel of the images with nothing found)
NONE = 'none'                         # imaged, nothing at the threshold
NO_DATA = 'no data'                   # no subband had the antennas to be imaged
FOUND = (DUAL, SINGLE, CANDIDATE)
ORDER = (DUAL, SINGLE, CANDIDATE, NONE, NO_DATA)


def better(a, b):
    """The higher of two classes"""
    if a is None:
        return b
    if b is None:
        return a
    return a if ORDER.index(a) <= ORDER.index(b) else b
