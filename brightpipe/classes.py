"""The classes a science field can carry in the catalog, in the order the
detections sheet shows them. The thresholds are in steps/catalog.py."""

DUAL = 'Dual-Band Detection'          # the threshold in one band, the other band's brightest pixel at the same position
SINGLE = 'Single-Band Detection'      # the threshold in one band only, above the noise ceiling
CANDIDATE = 'Single-Band Candidate'   # the threshold in one band only, not above the noise ceiling
NONE = 'none'                         # imaged, nothing at the threshold
NO_DATA = 'no data'                   # no subband had the antennas to be imaged
FOUND = (DUAL, SINGLE, CANDIDATE)
