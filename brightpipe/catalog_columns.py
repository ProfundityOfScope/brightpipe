"""
The columns of the three tables the catalog step writes into catalog/, each
as (name, type, unit, what it holds). tables.write puts the unit and the
text into the file's header. Positions are ICRS.
"""

from . import tables


# catalog.ecsv: a row per PyBDSF source of a cleaned science split, one bare row for a split without any.
# Everything here is as observed: no primary beam is taken out.
SPLIT_TABLE = [
    ('session', str, None, 'session code'),
    ('field', str, None, 'phase center'),
    ('subband', str, None, 'lower or upper'),
    ('freq_hz', float, 'Hz', 'mean frequency of the subband'),
    ('pc_ra', float, 'deg', 'phase center, right ascension'),
    ('pc_dec', float, 'deg', 'phase center, declination'),
    ('off_axis_arcmin', float, 'arcmin', 'offset of the phase center from its pointing center'),
    ('pb', float, None, 'primary-beam power at the phase center, 1 on axis (Airy pattern of a 25 m dish)'),
    ('n_ant', int, None, 'antennas with at least a quarter of their data unflagged'),
    ('flagged', float, None, 'flagged fraction of the data of the split'),
    ('rms', float, 'Jy/beam', 'robust rms of the dirty image (1.4826 x MAD), the source included'),
    ('resid_rms', float, 'Jy/beam', 'rms of the residual image; blank when the split was not cleaned'),
    ('rms_pred', float, 'Jy/beam', 'rms predicted from the visibilities for natural weights'),
    ('peak', float, 'Jy/beam', 'brightest pixel of the search box in the dirty image'),
    ('detect_snr', float, None, 'peak over rms: the detection statistic'),
    ('neg_peak_snr', float, None, 'depth of the most negative pixel of the dirty image, over rms'),
    ('peak_ra', float, 'deg', 'position of the brightest pixel, right ascension'),
    ('peak_dec', float, 'deg', 'position of the brightest pixel, declination'),
    ('peak_offset_mas', float, 'mas', 'distance of the brightest pixel from the phase center'),
    ('detected', bool, None, 'detect_snr reaches the detection threshold (imaging.DETECT_SNR)'),
    ('flux_limit', float, 'Jy/beam', 'the limit of this image: catalog.LIMIT_SIGMA times rms'),
    ('fitted_at', str, None, "where the split was cleaned and fitted: 'peak', its own brightest pixel, or 'source', "
                             "the pixel of the field's source"),
    ('n_src', int, None, 'PyBDSF sources in the fit box; 0 when nothing was fitted'),
    ('src_idx', int, None, 'number of this source among them'),
    ('ra', float, 'deg', 'fitted centroid, right ascension'),
    ('dec', float, 'deg', 'fitted centroid, declination'),
    ('ra_err', float, 'deg', 'PyBDSF error of the centroid in right ascension'),
    ('dec_err', float, 'deg', 'PyBDSF error of the centroid in declination'),
    ('fit_peak', float, 'Jy/beam', 'fitted peak'),
    ('fit_peak_err', float, 'Jy/beam', 'its PyBDSF error'),
    ('total', float, 'Jy', 'fitted total flux; every Gaussian has the size of the beam'),
    ('total_err', float, 'Jy', 'its PyBDSF error'),
    ('deconv_maj', float, 'deg', 'deconvolved major axis (zero: the size is fixed to the beam)'),
    ('deconv_min', float, 'deg', 'deconvolved minor axis'),
    ('deconv_pa', float, 'deg', 'deconvolved position angle'),
    ('note', str, None, 'why a row is bare'),
]


def band_columns(band):
    """The columns one subband has in catalog_fields.ecsv"""
    return [
        (f'{band}_freq_hz', float, 'Hz', f'mean frequency of the {band} subband'),
        (f'{band}_pb', float, None, f'primary-beam power at the phase center in the {band} subband, 1 on axis'),
        (f'{band}_detect_snr', float, None, "this band's dirty image at the pixel of the source, over its rms: "
                                            'what decides whether the band counts toward the class'),
        (f'{band}_rms', float, 'Jy/beam', 'robust rms of the dirty image, the source included'),
        (f'{band}_peak', float, 'Jy/beam', 'that pixel in the dirty image, as observed'),
        (f'{band}_peak_fraction', float, None, "that pixel over the band's own brightest pixel of the search box: "
                                               'near 1 when the band peaks at the source'),
        (f'{band}_snr', float, None, 'peak over the rms of the residual image, for a band that counts toward the class: '
                                     'the SNR to quote'),
        (f'{band}_flux', float, 'Jy', 'flux of a point source fitted to the visibilities of the band (uvmodelfit, '
                                      'position free, started at the source), divided by the primary beam; where '
                                      f'{band}_is_limit is true, the upper limit: catalog.LIMIT_SIGMA times rms, '
                                      'divided by the primary beam'),
        (f'{band}_flux_err', float, 'Jy', 'error of the flux: the rms of the dirty image and the error of the primary '
                                          'beam, in quadrature; blank for a limit'),
        (f'{band}_fit_east_mas', float, 'mas', 'where the fit of this band ended, east of the source position; blank '
                                               'when the position was held or the flux is a limit'),
        (f'{band}_fit_north_mas', float, 'mas', 'the same, north of the source position'),
        (f'{band}_is_limit', bool, None, f'{band}_flux is an upper limit: the band does not count toward the class, '
                                         'or nothing was found in the field'),
        (f'{band}_is_lower_limit', bool, None, f'{band}_flux is a lower limit: at the source the band reads under '
                                               'imaging.OWN_PEAK_FRACTION of its own brightest pixel, which sits on a '
                                               'sidelobe elsewhere'),
    ]


# catalog_fields.ecsv: a row per science phase center, with its one source. Fluxes have the primary beam taken out.
FIELD_TABLE = [
    ('session', str, None, 'session code'),
    ('field', str, None, 'phase center'),
    ('pointing', str, None, 'pointing center it was observed in'),
    ('vlass', str, None, 'VLASS source the phase center was placed on'),
    ('off_axis_arcmin', float, 'arcmin', 'offset of the phase center from its pointing center'),
    ('candidate_id', str, None, 'phase centers within catalog.CLUSTER_ARCSEC of each other share one'),
    ('is_primary', bool, None, 'the phase center of its candidate_id with the highest detect_snr'),
    ('class', str, None, 'Dual-Band Detection, Single-Band Detection, Single-Band Candidate, none, or no data'),
    ('pc_ra', float, 'deg', 'phase center, right ascension'),
    ('pc_dec', float, 'deg', 'phase center, declination'),
    ('ra', float, 'deg', 'the source: brightest pixel of the joint image of both subbands (of the home band where found_in '
                         'names a subband), right ascension; blank when nothing was found'),
    ('dec', float, 'deg', 'the source, declination'),
    ('offset_mas', float, 'mas', 'distance of the source from the phase center'),
    ('beam_pa', float, 'deg', "position angle of the beam of the image the source was found in"),
] + band_columns('lower') + band_columns('upper') + [
    ('alpha', float, None, 'spectral index between the two subbands, flux proportional to frequency^alpha'),
    ('alpha_err', float, None, 'its error; blank when alpha is a limit'),
    ('alpha_note', str, None, "'<' or '>' when one band is an upper limit and alpha is an upper or lower limit; "
                              "'withheld' when a band is a lower limit"),
    ('found_in', str, None, "the image that reached the detection threshold: 'joint', both subbands together, or the "
                            'subband whose own image did while the joint image did not'),
    ('joint_snr', float, None, 'brightest pixel of the joint dirty image over its rms; blank with one subband imaged'),
    ('joint_rms', float, 'Jy/beam', 'robust rms of the joint dirty image'),
    ('joint_neg_snr', float, None, 'depth of the most negative pixel of the joint dirty image, over rms'),
    ('home', str, None, 'the subband with the higher detect_snr at the source; it always counts toward the class'),
    ('lower_n_ant', int, None, 'antennas with at least a quarter of their data unflagged, lower subband'),
    ('upper_n_ant', int, None, 'antennas with at least a quarter of their data unflagged, upper subband'),
    ('note', str, None, 'limits, skipped subbands, a second peak in the box, a primary beam too low for a flux'),
]

# calibrators.ecsv: a row per calibrator split, a quality check
CAL_TABLE = [
    ('session', str, None, 'session code'),
    ('field', str, None, 'calibrator'),
    ('subband', str, None, 'lower or upper'),
    ('role', str, None, 'amp_cal or phase_cal'),
    ('n_ant', int, None, 'antennas with at least a quarter of their data unflagged'),
    ('flagged', float, None, 'flagged fraction of the data of the split'),
    ('flux_center', float, 'Jy', 'flux at the phase center from the averaged visibilities'),
    ('flux_model', float, 'Jy', 'sum of the clean components'),
    ('model_over_center', float, None, 'flux_model over flux_center'),
    ('resid_rms', float, 'Jy/beam', 'rms of the residual image'),
    ('dynamic_range', float, None, 'flux_model over resid_rms'),
    ('peak_offset_mas', float, 'mas', 'distance of the brightest pixel from the phase center'),
    ('niter_done', int, None, 'clean iterations used'),
    ('clean_ok', bool, None, 'the residual peak is no higher than the dirty peak and the residual rms at most 1.1 times the dirty rms'),
]
SPLIT_COLUMNS = tables.names(SPLIT_TABLE)
FIELD_COLUMNS = tables.names(FIELD_TABLE)
CAL_COLUMNS = tables.names(CAL_TABLE)
TABLES = {'catalog': SPLIT_TABLE, 'catalog_fields': FIELD_TABLE, 'calibrators': CAL_TABLE}
