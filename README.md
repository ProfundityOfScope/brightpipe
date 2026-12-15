# brightpipe

A CASA pipeline for the BrightOnes VLBA survey (project BB435): phase-referenced
snapshots of VLASS sources inside Fermi error ellipses, 16 sessions of about
60 fields each. One session directory goes in; calibrated splits, images,
detection tables and diagnostic plots come out. The human work per session is
meant to be reading `summary.md` and the plots, perhaps adding a flag line to
`config.json`, and rerunning once.

## Install and run

Needs monolithic CASA 6.7 and its Python 3.12. PyBDSF is optional; when
present the catalog step lists the components of each cleaned image with it.
No reported flux comes from PyBDSF.

```
<casa>/bin/python3 -m pip install -e .
<casa>/bin/python3 -m brightpipe.pipeline /data/BB435O               # run every step not yet complete
<casa>/bin/python3 -m brightpipe.pipeline /data/BB435O -f flagging   # rerun from a step
python tests/check.py                                                # the checks that need no CASA
```

A new session directory holds only the `.idifits` files and the
`<exp>_mpc.key` schedule file. The other tools (`plots`, `rollup`,
`association`, `shortlist`, `idi`, `schedule`) run the same way as
`-m brightpipe.<name>`; the docstring at the top of each module gives its
arguments.

## A session directory

```
BB435O/
  config.json  state.json  summary.md
  input/     idifits files and the schedule key, never touched after staging
  ms/        obs.ms and its flag versions
  cal/       calibration tables
  reports/   flag report, flag suggestions, schedule, calibrator search, per-split measurements
  plots/     <nn>_<plot>.png, numbered by the step that makes each
  logs/      one CASA log per run
  splits/    <field>_<subband>.ms
  images/    a png for every split, FITS cutouts for the cleaned ones and for the joint image of a detection
  catalog/   catalog_fields (a row per field), catalog (a row per split), calibrators, associations,
             selection (ECSV: units and column descriptions in each header) and imaging_summary.txt
```

Everything except `input/` can be regenerated. Paths in `state.json` are
relative, so a session directory can be moved. `config.json` is written on
the first run; `brightpipe/config.py` documents its keys.

## Steps

| step | does |
|---|---|
| `prepwork` | checks the IDI files against the schedule key and stages them |
| `importdata` | one MS from all files, online flags, averaged to 64 channels and 2 s |
| `fixgains` | gain curves from the ANTAB into the MS |
| `flagging` | quack, `manual_flags`, tfcrop |
| `apriorical` | accor, gain curve, Tsys; writes flag suggestions |
| `calibratorsearch` | picks the reference antenna and delay scan; instrumental delay |
| `globalfringefit` | fringe fit on every calibrator scan, per subband, applied with linear interpolation in time |
| `bandpass` | bandpass on the amplitude calibrators, edge flags, ACSCL |
| `applysplit` | applycal, light rflag, one split per field and subband |
| `imaging` | dirty image of each band and of both together; one source per field, at the peak of the joint image; `uvmodelfit` for the flux of each band that counts; boxed clean |
| `catalog` | one row per field with its class, fluxes and spectral index, from imaging's records; summary plots |
| `association` | likelihood ratio of each detection against its Fermi source; every phase center against its ellipse |

A session imaged by an earlier version stops in the catalog step with a
message that says to rerun with `-f imaging`.

## Where each number comes from

The columns of `catalog/catalog_fields.ecsv`, the function that fills each,
and the CASA task behind it. `<band>` is `lower` or `upper`.

| column | function | CASA task |
|---|---|---|
| `ra`, `dec`, `offset_mas` | `imaging.joint_image`, `imaging.find_source` | `tclean` (niter=0) on both splits together, `imstat` for the brightest pixel |
| `joint_snr`, `joint_rms` | `imaging.joint_image` | the same image, `imstat` |
| `<band>_rms`, `<band>_peak`, `<band>_detect_snr` | `imaging.dirty_image`, `imaging.read_band` | `tclean` (niter=0) on the band's split, `imstat`; the pixel of the source read from that image |
| `class`, `home`, `found_in` | `catalog.classify`, `imaging.counted` | none: thresholds on the numbers above |
| `<band>_flux`, `<band>_fit_east_mas`, `<band>_fit_north_mas` | `imaging.fit_band`, `uvfit.fit_point` | `uvmodelfit` (point source, flux and position free), read back from its component list |
| `<band>_flux_err` | `catalog.band_flux`, `catalog.beam_corrected` | none: the dirty-image rms and the primary-beam error |
| `<band>_snr` | `imaging.clean_source`, `catalog.band_snr` | `tclean` (boxed clean), `imstat` on the residual |
| `<band>_pb` | `primarybeam.pb_gain` | none: Airy pattern of a 25 m dish |
| `alpha`, `alpha_err` | `catalog.spectral_index` | none: from the two fluxes |

The thresholds are named constants at the top of `brightpipe/steps/imaging.py`
and `brightpipe/steps/catalog.py`, each with a comment on where it came from.

The association uses the 4FGL-DR3 positions and ellipses packaged in
`brightpipe/data/`; `fermi_catalog` in `config.json` names another release.
It also accounts for every scheduled phase center against the Fermi ellipse
it was selected for (`catalog/selection.ecsv`, `plots/12_fermi.png`) and draws
the likelihood ratio of each detection term by term
(`plots/12_associations.png`).

Once several sessions have run, `shortlist` joins them: a FITS table of the
sources whose likelihood ratio reaches a cutoff, one of every scored source,
and a PDF with a page per Fermi source. Run it in the folder that holds the session folders; it
writes there. The cutoff has to be given:

```
cd /data
<casa>/bin/python3 -m brightpipe.shortlist --lr <cutoff>
```

## License

BSD 3-Clause, see `LICENSE`. The files in `brightpipe/data/` keep the terms
of their sources.

## Development note

The original pipeline was written by hand before LLM tools were in use. LLMs
have since been used to orchestrate some of the testing and analysis steps,
and to help with parts of the later development.
