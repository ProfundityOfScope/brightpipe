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
b = _np.array([1.0e6, 5.0e6]); w = _np.array([1.0, 1.0]); lam = 0.065
cell_between = lam / (2 * 3.0e6) * _img.MAS     # grid radius 3000 km: the 5000 km point falls off
check(abs(_img.offgrid_weight(b, w, lam, cell_between) - 0.5) < 1e-9, 'offgrid_weight counts the weight beyond the grid radius')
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
def _one(snr, other=None):
    bands = {'upper': {'snr': snr}}
    if other is not None:
        bands['lower'] = {'snr': other}
    return {'via': 'joint', 'snr': snr, 'home': 'upper', 'bands': bands}
check(_cat.DETECT_SNR < _cat.NOISE_CEILING_SNR and _cat.classify(_one(_cat.DETECT_SNR + 0.01)) == _cat.CANDIDATE
      and _cat.classify(_one(_cat.NOISE_CEILING_SNR + 0.01)) == _cat.SINGLE
      and _cat.classify(_one(_cat.DETECT_SNR - 0.01)) == 'none',
      'classify: a source at the threshold is a candidate up to the noise ceiling and a detection above it')
check(_cat.classify(_one(8.0, _cat.BAND_SNR)) == _cat.DUAL and _cat.classify(_one(8.0, _cat.BAND_SNR - 0.01)) == _cat.SINGLE
      and _cat.classify(_one(5.9, 7.0)) == 'none',
      'classify: dual-band needs the threshold in the image the source was found in and BAND_SNR in the other band at its pixel')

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
elsewhere = {}          # (subband, x, y): what a band's dirty image holds at a pixel that is not its brightest
def _band(subband, snr, east, north, freq, pixel=(100, 100), at=None):
    """A split record with its brightest pixel at ``pixel``; ``at`` = {(x, y): snr} is what its
    dirty image holds at other pixels"""
    for (x, y), value in (at or {}).items():
        elsewhere[(subband, x, y)] = value * 1e-4
    return {'subband': subband, 'peak_snr': snr, 'rms': 1e-4, 'peak': snr * 1e-4, 'beam': [2.0, 8.0, 0.0],
            'n_ant': 6, 'peak_pixel': list(pixel), 'peak_offset_mas': [east, north], 'path': f'splits/P1_{subband}.ms',
            'offset_mas': float(np.hypot(east, north)), 'freq': freq, 'ra': 270.0, 'dec': -25.0}
def _joint(snr, pixel=(100, 100), east=0.0, north=0.0):
    return {'bands': ['lower', 'upper'], 'rms': 7e-5, 'peak': snr * 7e-5, 'snr': snr, 'neg_snr': 4.4,
            'pixel': list(pixel), 'offset_mas': [east, north], 'beam': [1.0, 4.0, 10.0], 'psf_sidelobe': 0.4,
            'cell': 1.0, 'imsize': 200}
cleaned = []
def _fake_pixel(path, x, y):
    subband = os.path.basename(path).split('_')[1].split('.')[0]
    return elsewhere[(subband, x, y)]
def _fake_clean(subband, split, pixel):
    cleaned.append((subband, pixel))
    flux = split['peak'] if pixel == split['peak_pixel'] else 7e-4
    return {'cleaned': True, 'clean_ok': True, 'flux_model': flux, 'clean_pixel': pixel}
fits = []               # every fit asked for: (split, flux, east, north, free)
fit_mode = ['good']     # what the stand-in for the visibility fit does: good, wanders or fails
def _fake_fit(vis, ra, dec, flux, east, north, free=True, workdir=None):
    fits.append((os.path.basename(vis), flux, east, north, free))
    if fit_mode[0] == 'fails':
        return None
    if fit_mode[0] == 'wanders' and free:
        return flux * 2, east + 30.0, north
    if free:
        return flux, east + 0.2, north - 0.1
    return flux * 0.9, east, north
real_fit = _img.uvfit.fit_point
_img.uvfit.fit_point = _fake_fit
real_pixel = _img.pixel_value
_img.pixel_value = _fake_pixel
def _fit(subbands, source):
    """The fit of every band that counts, as run() makes it after find_source"""
    if source is not None and source['snr'] >= _img.DETECT_SNR:
        for name, seen in source['bands'].items():
            if _img.counted(source, name):
                seen.update(_img.fit_band(_Ctx(), subbands[name], seen))
def _field(lower, upper, joint):
    """find_source, then the fit and the one clean of each band that run() makes after it"""
    del cleaned[:]
    del fits[:]
    subbands = {'lower': lower, 'upper': upper}
    source = _img.find_source(_Ctx(), 'P1', subbands, joint)
    _fit(subbands, source)
    for name, split in subbands.items():
        pixel = _img.where_to_clean(split, source, name)
        if pixel is not None:
            split.update(_fake_clean(name, split, pixel))
    return subbands, source
# both bands peak where the joint image does
subbands, found = _field(_band('lower', 8.0, 0.0, 0.0, 4.9e9), _band('upper', 6.5, 0.0, 0.0, 7.6e9), _joint(10.0))
near = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['via'] == 'joint' and found['snr'] == 10.0 and found['home'] == 'lower'
      and cleaned == [('lower', [100, 100]), ('upper', [100, 100])],
      'find_source: the brightest pixel of the joint image is the source, the stronger band there its home, both cleaned there')
check(near['class'] == _cat.DUAL and abs(near['upper_flux'] - 6.5e-4) < 1e-12 and near['upper_flux_err'] == 1e-4 and near['found_in'] == 'joint' and near['joint_snr'] == 10.0
      and near['upper_peak_fraction'] == 1.0 and near['upper_is_lower_limit'] is False and near['beam_pa'] == 10.0
      and 'brightest pixel of its box' not in near['note'] and 'match_snr' not in _cat.FIELD_COLUMNS
      and near['upper_fit_east_mas'] == 0.2 and near['upper_fit_north_mas'] == -0.1
      and [f[0] for f in fits] == ['P1_lower.ms', 'P1_upper.ms'] and abs(fits[1][1] - 6.5e-4) < 1e-12 and fits[1][4] is True,
      'field_row_for: a dual-band row from the joint record, the flux a free fit to the visibilities started at the source')

# one source on two sidelobes (P189P00 in BB435A): the upper band's brightest pixel 60 mas off, 6.4 sigma at the source
subbands, found = _field(_band('lower', 14.0, 0.0, 0.0, 4.9e9),
                         _band('upper', 9.0, 60.0, 0.0, 7.6e9, pixel=(40, 100), at={(100, 100): 6.4}), _joint(15.0))
one = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['home'] == 'lower' and cleaned == [('lower', [100, 100]), ('upper', [100, 100])]
      and abs(found['bands']['upper']['own_fraction'] - 6.4 / 9.0) < 1e-9,
      'find_source: a band is read and cleaned at the joint pixel, not at its own brightest pixel on a sidelobe')
check(one['class'] == _cat.DUAL and one['upper_detect_snr'] == 6.4 and abs(one['upper_flux'] - 6.4e-4) < 1e-12
      and one['upper_is_lower_limit'] is True and one['lower_is_lower_limit'] is False and one['upper_is_limit'] is False
      and one['alpha'] is None and one['alpha_note'] == 'withheld' and one['upper_peak_fraction'] == 0.71
      and 'upper: the brightest pixel of its box, 9.0 sigma, is 60 mas from the source' in one['note']
      and 'its flux is a lower limit' in one['note'] and _cat.field_classes([one]) == {'P1': _cat.DUAL},
      'a counted band under OWN_PEAK_FRACTION of its own peak keeps its flux as a lower limit, and no index is given')
subbands, found = _field(_band('lower', 14.0, 0.0, 0.0, 4.9e9),
                         _band('upper', 9.0, 60.0, 0.0, 7.6e9, pixel=(40, 100), at={(100, 100): 7.5}), _joint(15.0))
kept = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(kept['upper_is_lower_limit'] is False and kept['alpha'] is not None and kept['alpha_note'] == '',
      'at or above OWN_PEAK_FRACTION the flux stands and the index is given')

fit_mode[0] = 'wanders'
_fit(subbands, found)
held = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(abs(held['upper_flux'] - 0.9 * 7.5e-4) < 1e-12 and held['upper_fit_east_mas'] is None and held['upper_is_limit'] is False
      and 'upper: the free fit ended 30.0 mas from the source, position held' in held['note'],
      'a free fit that leaves its peak is made again with the position held, and the row says so')
fit_mode[0] = 'fails'
_fit(subbands, found)
empty = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(empty['class'] == _cat.DUAL and empty['upper_is_limit'] is True and 'upper: no fit at the source' in empty['note'],
      'a counted band whose fit fails both ways gives a limit and says so')
fit_mode[0] = 'good'

# the other band has nothing at the source and a peak elsewhere: a limit, and not a second source
subbands, found = _field(_band('lower', 14.0, 0.0, 0.0, 4.9e9),
                         _band('upper', 9.0, 600.0, 0.0, 7.6e9, pixel=(10, 100), at={(100, 100): 3.2}), _joint(12.0))
far = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(far['class'] == _cat.SINGLE and ('upper', [10, 100]) in cleaned and far['upper_is_limit'] is True
      and abs(far['upper_flux'] - _cat.LIMIT_SIGMA * 1e-4) < 1e-12 and far['upper_flux_err'] is None
      and far['lower_is_limit'] is False and far['alpha_note'] == '<' and far['upper_detect_snr'] == 3.2
      and far['upper_is_lower_limit'] is False
      and 'is 600 mas from the source' in far['note'] and 'upper: 6 sigma limit' in far['note'],
      'a band under BAND_SNR at the source gives a limit, not the flux of the unrelated peak it was cleaned at')

# the joint image under the threshold, one band over it in its own image: the source of that band, as before
subbands, found = _field(_band('lower', 6.8, 20.0, 30.0, 4.9e9, pixel=(80, 130), at={(100, 100): 3.0}),
                         _band('upper', 4.0, 0.0, 0.0, 7.6e9, at={(80, 130): 2.0}), _joint(5.5))
alone = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['via'] == 'band' and found['home'] == 'lower' and found['snr'] == 6.8
      and found['bands']['upper']['pixel'] == [80, 130] and cleaned == [('lower', [80, 130])],
      'find_source: under the threshold in the joint image, a band at the threshold in its own image is the source')
check(alone['class'] == _cat.SINGLE and alone['found_in'] == 'lower' and alone['offset_mas'] == round(float(np.hypot(20.0, 30.0)), 2)
      and alone['joint_snr'] == 5.5 and alone['upper_is_limit'] is True and alone['beam_pa'] == 0.0,
      'field_row_for: a source found in one band sits at that band\'s brightest pixel and says which band')

# nothing anywhere: the record sits on the brightest pixel of the joint image, the control
subbands, found = _field(_band('lower', 4.8, 300.0, 100.0, 4.9e9, pixel=(20, 20), at={(100, 100): 3.9}),
                         _band('upper', 4.6, 0.0, 200.0, 7.6e9, pixel=(100, 180), at={(100, 100): 2.9}), _joint(5.2))
noise = _cat.field_row_for(_Ctx(), 'P1', subbands, found)
check(found['via'] == 'joint' and cleaned == [] and noise['class'] == 'none' and noise['upper_detect_snr'] == 2.9
      and noise['ra'] is None and noise['found_in'] is None
      and _cat.band_control([noise, near]) == {'snr': 2.9, 'field': 'P1', 'fields': 1},
      'a field without a detection is read at the brightest pixel of its joint image: the chance rate of a band counting')
check(noise['lower_is_limit'] is True and noise['upper_is_limit'] is True and noise['lower_flux_err'] is None
      and abs(noise['lower_flux'] - _cat.LIMIT_SIGMA * 1e-4) < 1e-12 and noise['lower_snr'] is None and noise['alpha'] is None
      and noise['lower_is_lower_limit'] is None,
      'a field with nothing found carries a limit in each imaged band, not a flux')

# one band imaged: no joint image, the band's own brightest pixel decides
lone = {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': _band('upper', 7.0, 5.0, 5.0, 7.6e9)}
source = _img.find_source(_Ctx(), 'P1', lone, None)
_fit(lone, source)
single = _cat.field_row_for(_Ctx(), 'P1', lone, source)
check(source['via'] == 'band' and source['joint'] is None and single['class'] == _cat.SINGLE
      and single['found_in'] == 'upper' and single['joint_snr'] is None and '3 usable antennas' in single['note'],
      'a field with one band imaged has no joint image and is decided on that band')
unimaged = {'lower': dict(short, ra=270.0, dec=-25.0), 'upper': dict(short, ra=270.0, dec=-25.0)}
bare = _cat.field_row_for(_Ctx(), 'P1', unimaged, _img.find_source(_Ctx(), 'P1', unimaged, None))
check(bare['class'] == _cat.NO_DATA and '3 usable antennas' in bare['note'],
      'a field with no image has no source and keeps one row')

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
unfitted = _img.find_source(_Ctx(), 'P1', lone, None)
check(_refused(unfitted) and _refused([]) and _refused({'snr': 9.0}) and not _refused(source) and not _refused(None),
      'check_sources: a record without the joint rule or without the fit asks for -f imaging; a current one passes')
_img.pixel_value = real_pixel
_img.uvfit.fit_point = real_fit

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
    got = _uvfit.fit_point(vis, 270.0, -25.0, 1e-3, 5.0, -8.0, free=True, workdir=work)
    call = calls[0]
    check(abs(got[0] - 2e-3) < 1e-15 and abs(got[1] - 10.0) < 1e-6 and abs(got[2] + 20.0) < 1e-6,
          'fit_point: the flux and the position of the fitted component, as offsets from the phase center in mas')
    check(call['comptype'] == 'P' and call['sourcepar'] == [1e-3, 0.005, -0.008] and call['varypar'] == [True, True, True]
          and call['vis'] != vis and os.path.dirname(os.path.dirname(call['vis'])) == work
          and os.listdir(work) == [],
          'fit_point: uvmodelfit runs on a copy of the split made in the work folder and removed afterward')
    _uvfit.fit_point(vis, 270.0, -25.0, 1e-3, 5.0, -8.0, free=False, workdir=work)
    check(calls[1]['varypar'] == [True, False, False], 'fit_point: with free False the position is held')

check(_cat.spectral_index({'freq': 4.9e9}, {'freq': 7.6e9}, 1e-3, -1.0, 1e-3, -1.0) == (None, None, '')
      and _cat.spectral_index({'freq': 4.9e9}, {'freq': 7.6e9}, 1e-3, -1.0, 1e-3, 1e-4)[2] == '>',
      'spectral_index: two limits give no index, one limit a limit')

# --- what is reported of a band that counts: the residual rms, and the primary beam taken out
at = {'pixel': [50, 50], 'peak': 1e-3, 'snr': 9.0}
check(_cat.band_snr(at, {'clean_pixel': [50, 50], 'resid_rms': 5e-5}) == 20.0
      and _cat.band_snr(at, {'clean_pixel': [60, 60], 'resid_rms': 5e-5}) is None
      and _cat.band_snr(at, {'clean_pixel': [50, 50]}) is None,
      'the reported SNR of a band is its peak over the residual rms of the image cleaned at that pixel')
from brightpipe import schedule as _sched, primarybeam as _pb
half_power = math.degrees(_pb.PB_HALF_POWER_X * 299792458.0 / (math.pi * _pb.PB_DIAMETER_M * 7.632e9)) * 60.0
off = {'pointing_offset_arcmin': half_power, 'freq': 7.632e9}
flux, err, note = _cat.beam_corrected(1e-3, 1e-4, off)
check(_cat.beam_gain(off) == 0.5 and abs(flux - 2e-3) < 1e-12 and note is None
      and abs(err - math.hypot(1e-4, 1e-3 * _pb.PB_ERROR_AT_HALF) / 0.5) < 1e-12,
      'a flux is divided by the beam gain and takes the beam error in quadrature: 12% at half power')
check(_cat.beam_corrected(1e-3, -1.0, off) == (2e-3, -1.0, None)
      and _cat.beam_corrected(1e-3, 1e-4, {'pointing_offset_arcmin': 0.0, 'freq': 7.632e9}) == (1e-3, 1e-4, None)
      and _cat.beam_corrected(1e-3, 1e-4, {'freq': 7.632e9}) == (1e-3, 1e-4, None)
      and _cat.beam_corrected(None, None, off) == (None, None, None),
      'a limit stays a limit, a source on the axis is untouched, and a field with no offset in the key is left alone')
far = _cat.beam_corrected(1e-3, 1e-4, {'pointing_offset_arcmin': 4.9, 'freq': 7.632e9})
check(far[0] is None and far[1] is None and 'under 0.2' in far[2],
      'under 20% of the beam a band gets no flux, and the note says why')

class _Quiet:
    sources = {'P1': {'lower': {'neg_peak_snr': 5.2}, 'upper': {'neg_peak_snr': 5.8}},
               'P2': {'lower': {'neg_peak_snr': 6.9}, 'upper': {'skipped': 'x'}},
               'CAL': {'lower': {'neg_peak_snr': 9.0}}}
    detections = {'P1': {'joint': {'neg_snr': 5.4}}, 'P2': {'joint': {'neg_snr': 7.0}}}
ceiling = _cat.session_ceiling(_Quiet(), [{'field': 'P1', 'class': 'none'}, {'field': 'P2', 'class': _cat.SINGLE}])
check(ceiling['snr'] == 5.8 and ceiling['field'] == 'P1' and ceiling['subband'] == 'upper' and ceiling['images'] == 2,
      'the noise ceiling is the deepest negative among the images of fields with nothing found')
check(ceiling['joint'] == {'snr': 5.4, 'field': 'P1', 'images': 1},
      'the same is measured on the joint images of those fields')

class _Old:
    sources = {'P1': {}}
    detections = {'P1': []}
    def is_science(self, name):
        return True
    def wanted(self, name):
        return True
try:
    _cat.check_sources(_Old())
    refused = False
except RuntimeError as e:
    refused = 'rerun with -f imaging' in str(e)
_Old.detections = {'P1': {'home': 'lower', 'bands': {}}}
try:
    _cat.check_sources(_Old())
    refused_band = False
except RuntimeError as e:
    refused_band = 'rerun with -f imaging' in str(e)
_Old.detections = {'P1': None}
_cat.check_sources(_Old())
check(refused and refused_band,
      'the catalog step refuses a session imaged before the joint image decided the source, and takes a field with none')

# --- two phase centers on one source are one candidate, across RA = 0 too; the stronger is primary
pair = [{'pc_ra': 359.99999, 'pc_dec': -25.0, 'lower_detect_snr': 7.0, 'upper_detect_snr': None},
        {'pc_ra': 0.00001, 'pc_dec': -25.0, 'lower_detect_snr': 9.0, 'upper_detect_snr': 8.0},
        {'pc_ra': 10.0, 'pc_dec': -25.0, 'lower_detect_snr': None, 'upper_detect_snr': None}]
_cat.cluster(pair)
check(pair[0]['candidate_id'] == pair[1]['candidate_id'] != pair[2]['candidate_id']
      and not pair[0]['is_primary'] and pair[1]['is_primary'] and pair[2]['is_primary'],
      'cluster: centers within an arcsec share a candidate id across RA = 0, and the stronger one is primary')
check(_sched.pointing_number('P211P00') == 'P211' and _sched.pointing_number('1727-29A') == '',
      'pointing_number takes the pointing from a phase center name, and nothing from any other')
