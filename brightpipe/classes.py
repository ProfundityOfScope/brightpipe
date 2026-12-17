"""
The two thresholds a source is held against and the classes that follow.

Both thresholds are meant to be played with: change one, rerun the session
with ``-f catalog`` (half a minute) and the shortlist after it. The imaging
step measures and fits every field whatever they are, and the catalog
carries the measured values (``joint_snr``, ``lower_snr``, ``upper_snr``),
so a table made at a low threshold can also be filtered afterward. Only
the cleaned pictures follow the thresholds of the imaging run: a source let
in later is shown on its dirty image.
"""

DETECT_SNR = 6.0    # image plane: the brightest pixel of the joint image over its rms, for a field to
                    # have a source (Seth, 2026-12-15)
FIT_SNR = 5.0       # visibility plane: the flux uvmodelfit gives a band over the rms of the band's dirty
                    # image, for the band to count (Seth, 2026-12-15). Fitted at the brightest joint pixel
                    # of 62 empty fields of BB435A and BB435O the weaker band reaches 4.1 at most

DUAL = 'Dual-Band Detection'          # a source in the joint image, and the fit of both bands counts
SINGLE = 'Single-Band Detection'      # a source with one band that counts, or with data in one band only
NONE = 'none'                         # imaged, nothing at the threshold
NO_DATA = 'no data'                   # no subband had the antennas to be imaged
FOUND = (DUAL, SINGLE)
ORDER = (DUAL, SINGLE, NONE, NO_DATA)


def better(a, b):
    """The higher of two classes"""
    if a is None:
        return b
    if b is None:
        return a
    return a if ORDER.index(a) <= ORDER.index(b) else b
