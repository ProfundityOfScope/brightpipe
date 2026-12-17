import os, sys, json, types, tempfile, importlib

PKG_ROOT = sys.argv[1]
sys.path.insert(0, PKG_ROOT)

# Stub the CASA-only deps so step modules import without CASA
for name in ('casatasks', 'casatools', 'bdsf'):
    sys.modules[name] = types.ModuleType(name)

from brightpipe.config import Config
from brightpipe.context import PipelineContext, CalTable
import math

def check(cond, msg):
    print(('PASS ' if cond else 'FAIL ') + msg)
    if not cond:
        sys.exit(1)

# --- imaging geometry (CASA-free)
from brightpipe.steps import imaging as _img
check(_img.box_halfwidth(-10.0) == 1.0 and abs(_img.box_halfwidth(-30.0) - 1.25) < 1e-9 and _img.box_halfwidth(-50.0) == 1.5,
      'box half-width: 1.0 arcsec north of -20, 1.5 south of -40, linear between')
import numpy as _np
yy, xx = _np.mgrid[-128:128, -128:128]
sig_x, sig_y = 3.0, 6.0                          # FWHM 7.06 px along x, 14.13 px along y
psf = _np.exp(-0.5 * ((xx / sig_x) ** 2 + (yy / sig_y) ** 2))
minor, major, pa = _img.beam_widths(psf, 1.0)
check(abs(minor - 7.06) < 0.25 and abs(major - 14.13) < 0.25 and pa == 0.0,
      f'beam_widths finds the minor and major FWHM and the major axis north-south: {minor:.2f} {major:.2f} {pa}')
psf_ew = _np.exp(-0.5 * ((xx / sig_y) ** 2 + (yy / sig_x) ** 2))
check(_img.beam_widths(psf_ew, 1.0)[2] == 90.0, 'beam_widths: an east-west major axis is position angle 90')
fringe = 299792458.0 / 7.9e9 / 8.611e6 * _img.MAS        # the longest VLBA baseline at the top of the upper band
check(_img.CELL_MAS < fringe / 2, 'the cell samples the longest baseline the array has, at the highest frequency')
with tempfile.TemporaryDirectory() as tmp:
    prefix = os.path.join(tmp, 'P1')
    for ext in ('.fits', '_dirty.fits', '.png', '.fits.pybdsf.log', '.ms'):
        open(prefix + ext, 'w').close()
    sys.modules['casatasks'].rmtables = lambda paths: None
    _img.clear_products(prefix)
    check(not os.path.exists(prefix + '.fits') and not os.path.exists(prefix + '.png')
          and not os.path.exists(prefix + '.fits.pybdsf.log') and os.path.exists(prefix + '.ms'),
          'clear_products removes image products and the PyBDSF log, and leaves the split MS')
flagged = {'BR': 1.0, 'FD': 0.14, 'HN': 0.66, 'LA': 0.75, 'MK': 0.83, 'OV': 0.97}
check(_img.antennas_with_data(flagged, _img.MIN_ANTENNA_DATA) == 3 and _img.antennas_with_data(flagged, 0.0) == 5,
      'antennas_with_data: a quarter of the data unflagged counts, a sliver does not, an empty antenna never')
check(_img.usable_antennas(flagged) == 3 and _img.usable_antennas(flagged) < _img.MIN_ANTENNAS,
      'usable_antennas: three antennas with a quarter of their data are short of the four a split needs')
from brightpipe.steps import catalog as _cat
short = {'skipped': '3 usable antennas, 4 needed'}
twin = {'skipped': 'duplicate phase center of P1', 'duplicate_of': 'P1'}
check(_cat.unimaged_class({'lower': short, 'upper': short}) == _cat.NO_DATA
      and _cat.unimaged_class({'lower': short}) == _cat.NO_DATA
      and _cat.unimaged_class({'lower': twin, 'upper': twin}) == 'none',
      'a field with no image is no data when its subbands lacked antennas, and none when it is a duplicate phase center')
# --- the two thresholds and the two classes
from brightpipe import classes as _classes
def _source(snr, lower=None, upper=None):
    """A joint image's record, with the fit of each band given in sigma of an rms of 1e-4"""
    fit = {}
    for name, sigma in (('lower', lower), ('upper', upper)):
        if sigma is not None:
            fit[name] = {'flux': sigma * 1e-4, 'moved_mas': [0.2, -0.1]}
    return {'bands': list(fit), 'snr': snr, 'neg_snr': 4.4, 'rms': 7e-5, 'peak': snr * 7e-5, 'pixel': [100, 100],
            'offset_mas': [30.0, 40.0], 'radec': [270.00001, -24.99999], 'beam': [1.0, 4.0, 10.0], 'cell': 1.0, 'imsize': 200, 'fit': fit}
def _split(subband, freq, rms=1e-4):
    return {'subband': subband, 'rms': rms, 'n_ant': 6, 'path': f'splits/P1_{subband}.ms', 'freq': freq,
            'ra': 270.0, 'dec': -25.0}
pair = {'lower': _split('lower', 4.4e9), 'upper': _split('upper', 7.6e9)}
def _class(source):
    return _cat.classify(source, _cat.bands_that_count(source, pair))
detect, fit_snr = _classes.DETECT_SNR, _classes.FIT_SNR
check(_class(_source(detect, 9.0, fit_snr)) == _cat.DUAL and _class(_source(detect, 9.0, fit_snr - 0.01)) == _cat.SINGLE
      and _class(_source(detect - 0.01, 9.0, 9.0)) == 'none' and _class(_source(detect, upper=9.0)) == _cat.SINGLE,
      'classify: a source needs DETECT_SNR in the joint image; dual-band when both fits reach FIT_SNR, else single-band')
check(_cat.bands_that_count(_source(6.1, 4.2, 4.4), pair) == ['upper'] and _class(_source(6.1, 4.2, 4.4)) == _cat.SINGLE,
      'bands_that_count: with neither fit at FIT_SNR the stronger band is taken alone, so a detection always has a flux')

# --- how far apart two bands put their brightest pixel, in axes of the larger beam
low = {'beam': [2.0, 8.0, 0.0], 'peak_offset_mas': [0.0, 0.0]}            # major axis north-south
def _up(east, north):
    return {'beam': [1.0, 4.0, 0.0], 'peak_offset_mas': [east, north]}
check(_img.band_offset(low, _up(5.0, 20.0)) == (2.5, 2.5), 'band_offset: majors along and minors across the larger beam')

# --- the source of a field: the brightest pixel of the joint image, each band read there (the image reads are faked)
import numpy as np
class _Ctx:
    session_name = 'BB435X'
    def field_info(self, name):
        return {}
    def path(self, *parts):
        return '/'.join(parts)
both = _cat.field_row_for(_Ctx(), 'P1', pair, _source(12.0, 9.0, 7.0))
check(both['class'] == _cat.DUAL and both['found_in'] == 'joint' and both['joint_snr'] == 12.0 and both['offset_mas'] == 50.0
      and (both['ra'], both['dec']) == (270.00001, -24.99999)
      and abs(both['upper_flux'] - 7e-4) < 1e-12 and both['upper_flux_err'] == 1e-4 and both['upper_is_limit'] is False
      and both['upper_snr'] == 7.0 and both['upper_fit_east_mas'] == 0.2 and both['upper_fit_north_mas'] == -0.1
      and both['alpha'] is not None and both['alpha_err'] is not None and both['alpha_note'] == '' and both['beam_pa'] == 10.0
      and both['note'] == '',
      'field_row_for: a dual-band row has the joint position, both fitted fluxes and an index with its error')
weak = _cat.field_row_for(_Ctx(), 'P1', pair, _source(12.0, 11.0, 4.0))
check(weak['class'] == _cat.SINGLE and weak['upper_is_limit'] is True and abs(weak['upper_flux'] - fit_snr * 1e-4) < 1e-12
      and weak['upper_flux_err'] is None and weak['upper_snr'] == 4.0 and abs(weak['upper_fit_flux'] - 4e-4) < 1e-12
      and weak['alpha_note'] == '<' and weak['alpha_err'] is None and 'upper: under 5 sigma' in weak['note'],
      'a band under FIT_SNR keeps its fitted flux and ratio, and its flux is FIT_SNR times the rms: the index is a limit')
other = _cat.field_row_for(_Ctx(), 'P1', pair, _source(12.0, 4.0, 11.0))
check(other['lower_is_limit'] is True and other['alpha_note'] == '>', 'with the lower band weak the index is a lower limit')
noise = _cat.field_row_for(_Ctx(), 'P1', pair, _source(5.2, 3.9, 2.9))
check(noise['class'] == 'none' and noise['ra'] is None and noise['found_in'] is None and noise['alpha'] is None
      and noise['lower_is_limit'] is True and abs(noise['lower_flux'] - detect * 1e-4) < 1e-12 and noise['lower_snr'] == 3.9
      and noise['note'] == ''
      and _cat.noise_control([noise, both]) == {'fields': 1, 'peak': 5.2, 'negative': 4.4, 'weaker': 2.9, 'field': 'P1'},
      'a field with nothing found carries DETECT_SNR limits and its fits, which measure what noise does')
lone = {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': _split('upper', 7.6e9)}
single = _cat.field_row_for(_Ctx(), 'P1', lone, _source(7.5, upper=7.4))
check(single['class'] == _cat.SINGLE and single['found_in'] == 'upper' and single['joint_snr'] == 7.5
      and single['upper_is_limit'] is False and single['lower_flux'] is None and single['alpha'] is None
      and '3 usable antennas' in single['note'],
      'a field with data in one band is decided on that band, fitted the same way, and has no index, not even a limit')
failed = _source(12.0, 11.0, 6.0)
failed['fit']['upper'] = None
failed = _cat.field_row_for(_Ctx(), 'P1', pair, failed)
check(failed['class'] == _cat.SINGLE and failed['upper_is_limit'] is True and failed['upper_snr'] is None
      and 'upper: uvmodelfit failed' in failed['note'], 'a band whose fit fails does not count, and the row says so')
unimaged = {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': dict(short, ra=270.0, dec=-25.0)}
bare = _cat.field_row_for(_Ctx(), 'P1', unimaged, None)
check(bare['class'] == _cat.NO_DATA and '3 usable antennas' in bare['note'], 'a field with no image keeps one row')

# --- the fits: every imaged band, started at the brightest pixel of the joint image with its flux
fits = []
def _fake_fit(vis, ra, dec, flux, east, north, workdir=None):
    fits.append((os.path.basename(vis), flux, east, north))
    return None if 'upper' in vis else (2e-3, east + 0.5, north - 0.25)
real_fit = _img.uvfit.fit_point
_img.uvfit.fit_point = _fake_fit
source = _source(5.0, 1.0, 1.0)
got = _img.fit_bands(_Ctx(), pair, source)
_img.uvfit.fit_point = real_fit
check(fits == [('P1_lower.ms', source['peak'], 30.0, 40.0), ('P1_upper.ms', source['peak'], 30.0, 40.0)]
      and got == {'lower': {'flux': 2e-3, 'moved_mas': [0.5, -0.25]}, 'upper': None},
      'fit_bands: both bands are fitted whatever the joint SNR, from its brightest pixel; a failed fit is None')

# --- the picture of a source: the joint image, centered and ringed at the source
seen = dict(_source(9.0, 8.0, 7.0), cutout_blc=[10, 20], fits='images/P1_joint.fits', cleaned=True)
sheet = _cat.sheet_row(_Ctx(), seen, 'P1', _cat.DUAL)
check(len(sheet['bands']) == 1 and sheet['bands'][0]['origin'] == (90, 80) and sheet['bands'][0]['peak'] == [30.0, 40.0]
      and sheet['bands'][0]['label'].startswith('joint image: 9.0 sigma') and sheet['center'] == [30.0, 40.0],
      'sheet_row: one panel, the joint image at the source')

# a session imaged by an earlier version: the catalog step says what to run, it does not crash
class _Old(_Ctx):
    sources = {'P1': lone}
    def is_science(self, name):
        return True
    def wanted(self, name):
        return True
def _refused(record):
    _Old.detections = {'P1': record}
    try:
        _cat.check_sources(_Old())
    except RuntimeError as e:
        return '-f imaging' in str(e)
    return False
check(_refused([]) and _refused({'via': 'joint', 'snr': 9.0}) and not _refused(source) and not _refused(None),
      'check_sources: a record without the fits asks for -f imaging; a current one passes')

# --- uvfit.fit_point: the uvmodelfit call it makes, and the component list read back as offsets
from brightpipe import uvfit as _uvfit
calls = []
def _fake_task(**kw):
    calls.append(kw)
    os.makedirs(kw['outfile'])
class _FakeList:
    def open(self, path): pass
    def done(self): pass
    def getfluxvalue(self, i): return [2e-3, 0.0, 0.0, 0.0]
    def getrefdir(self, i):
        return {'m0': {'value': math.radians(270.0 + 0.010 / 3600 / math.cos(math.radians(-25.0)))},
                'm1': {'value': math.radians(-25.0 - 0.020 / 3600)}}
sys.modules['casatasks'].uvmodelfit = _fake_task
sys.modules['casatools'].componentlist = _FakeList
with tempfile.TemporaryDirectory() as tmp:
    vis = os.path.join(tmp, 'P1_lower.ms')
    os.makedirs(vis)
    work = os.path.join(tmp, 'images')
    os.makedirs(work)
    got = _uvfit.fit_point(vis, 270.0, -25.0, 1e-3, 5.0, -8.0, workdir=work)
    call = calls[0]
    check(abs(got[0] - 2e-3) < 1e-15 and abs(got[1] - 10.0) < 1e-6 and abs(got[2] + 20.0) < 1e-6,
          'fit_point: the flux and the position of the fitted component, as offsets from the phase center in mas')
    check(call['comptype'] == 'P' and call['sourcepar'] == [1e-3, 0.005, -0.008] and call['varypar'] == [True, True, True]
          and call['vis'] != vis and os.path.dirname(os.path.dirname(call['vis'])) == work
          and os.listdir(work) == [],
          'fit_point: uvmodelfit runs on a copy of the split made in the work folder and removed afterward')

# --- the primary beam taken out
from brightpipe import schedule as _sched, primarybeam as _pb
half_power = math.degrees(_pb.PB_HALF_POWER_X * 299792458.0 / (math.pi * _pb.PB_DIAMETER_M * 7.632e9)) * 60.0
off = {'pointing_offset_arcmin': half_power, 'freq': 7.632e9}
flux, err, note = _cat.beam_corrected(1e-3, 1e-4, off)
check(_cat.beam_gain(off) == 0.5 and abs(flux - 2e-3) < 1e-12 and note is None
      and abs(err - math.hypot(1e-4, 1e-3 * _pb.PB_ERROR_AT_HALF) / 0.5) < 1e-12,
      'a flux is divided by the beam gain and takes the beam error in quadrature: 12% at half power')
check(_cat.beam_corrected(1e-3, None, off) == (2e-3, None, None)
      and _cat.beam_corrected(1e-3, 1e-4, {'pointing_offset_arcmin': 0.0, 'freq': 7.632e9}) == (1e-3, 1e-4, None)
      and _cat.beam_corrected(1e-3, 1e-4, {'freq': 7.632e9}) == (1e-3, 1e-4, None),
      'a limit stays a limit, a source on the axis is untouched, and a field with no offset in the key is left alone')
far = _cat.beam_corrected(1e-3, 1e-4, {'pointing_offset_arcmin': 4.9, 'freq': 7.632e9})
check(far[0] is None and far[1] is None and 'under 0.2' in far[2],
      'under 20% of the beam a band gets no flux, and the note says why')

# --- two phase centers on one source are one candidate, across RA = 0 too; the stronger is primary
pair = [{'pc_ra': 359.99999, 'pc_dec': -25.0, 'joint_snr': 7.0},
        {'pc_ra': 0.00001, 'pc_dec': -25.0, 'joint_snr': 9.0},
        {'pc_ra': 10.0, 'pc_dec': -25.0, 'joint_snr': None}]
_cat.cluster(pair)
check(pair[0]['candidate_id'] == pair[1]['candidate_id'] != pair[2]['candidate_id']
      and not pair[0]['is_primary'] and pair[1]['is_primary'] and pair[2]['is_primary'],
      'cluster: centers within an arcsec share a candidate id across RA = 0, and the stronger one is primary')
check(_sched.pointing_number('P211P00') == 'P211' and _sched.pointing_number('1727-29A') == '',
      'pointing_number takes the pointing from a phase center name, and nothing from any other')
