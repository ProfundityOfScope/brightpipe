"""
The primary beam of a VLBA antenna, as in Petrov 2021 (AJ 161, 14, "The wide-field VLBA
calibrator survey: WFCS", section 2.2 and the test before 2.6), which used this receiver
and these two bands (4.3 and 7.6 GHz).

Why it is needed: every antenna points at the pointing center for the whole scan. A phase
center is only a position the correlator's delay model is moved to; it does not move the
dishes. A source at a phase center 3' from the pointing center is therefore seen through
the antenna beam 3' off its axis. A baseline's amplitude is lowered by the product of its
two antennas' voltage patterns, which for identical dishes is the power pattern of one.
Our images are 3" across and the beam is arcminutes wide, so one number per image is the
whole correction: the flux, its error and a flux limit are divided by it. The peak over
rms of an image is a ratio and does not change, so no detection depends on it.

The pattern (Petrov's eq. 3) is the Airy pattern of a dish of diameter D:
    B(x) = (2 J1(x) / x)^2,  x = pi D theta / lambda
with D = 25 m. Its half-power width is 1.03 lambda / D: 9.7' at 4.37 GHz and 5.6' at
7.63 GHz (Petrov quotes 10' and 5.8' at 4.3 and 7.6 GHz). The upper band falls off 1.75
times faster with offset than the lower one, so an uncorrected spectral index reads too
steep: by 0.4 at 2', 1.0 at 3' and 2.0 at 4'.

How well it is known: Petrov pointed the VLBA off a strong source and compared the fringe
amplitudes with this pattern. At the offset where the power is halved they scattered by
12%, and by 3% once a pointing correction per antenna (up to 55") was solved for. He also
fitted effective diameters of 23.6 m (4.5 GHz) and 25.4 m (7.4 GHz), but they were 0.95
correlated with the pointing corrections and he applied none of this to his survey. We
cannot solve for pointing either, so we take the plain 25 m pattern and his 12%. A
pointing error changes the amplitude in proportion to the slope of the beam, which grows
about linearly with the offset inside the main beam, so the error we add is 12% at the
half-power offset and proportionally less nearer the axis (pb_error). It is added in
quadrature to the error of a corrected flux. His conclusion that the loss can be
calibrated "as far from the center as at a 20% level of the primary beam power pattern"
is our limit: under PB_MIN_GAIN a band gets no flux and no limit.

Not included: beam squint. These data are one polarization, so squint acts as a constant
pointing offset of every antenna and is part of what the 12% covers.

FOR THE PAPER, ready to lift: "All antennas tracked the pointing center, so a source at a
phase center away from it is attenuated by the antenna primary beam. Following Petrov
(2021), who used the same receiver and bands, we model the beam as the Airy pattern of a
25 m dish and divide each flux density, uncertainty and upper limit by its value at the
offset of the phase center and the central frequency of the band. To the uncertainty of a
corrected flux density we add in quadrature a term for antenna pointing errors that grows
linearly with the offset and equals 12% where the beam power is halved, the amplitude
scatter Petrov (2021) measured there. Where the beam power is below 20%, the limit to
which he showed the correction to hold, we report no flux density for that band."
"""

import math

from scipy.special import j1

from .ms import LIGHT_M_S

PB_DIAMETER_M = 25.0         # the dish
PB_HALF_POWER_X = 1.61634    # x at which the Airy pattern is 0.5
PB_ERROR_AT_HALF = 0.12      # fractional amplitude error at the half-power offset (Petrov 2021, no pointing corrections)
PB_MIN_GAIN = 0.2            # under this beam power a band gets no flux or limit (Petrov 2021)


def pb_x(offset_arcmin, freq_hz):
    """The Airy pattern's argument, pi D theta / lambda, at ``offset_arcmin``
    from the pointing center"""
    return math.pi * PB_DIAMETER_M * math.radians(offset_arcmin / 60.0) * freq_hz / LIGHT_M_S


def pb_gain(offset_arcmin, freq_hz):
    """Primary-beam power at ``offset_arcmin`` from the pointing center: the
    fraction of a source's flux an image there shows. The Airy pattern of a
    25 m dish; where it comes from is at the top of this module."""
    x = pb_x(offset_arcmin, freq_hz)
    if x < 1e-6:
        return 1.0
    return float((2.0 * j1(x) / x) ** 2)


def pb_error(offset_arcmin, freq_hz):
    """Fractional error of ``pb_gain``: PB_ERROR_AT_HALF at the half-power
    offset, linear in the offset"""
    return PB_ERROR_AT_HALF * pb_x(offset_arcmin, freq_hz) / PB_HALF_POWER_X
