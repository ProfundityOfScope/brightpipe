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
`association`, `idi`, `schedule`) run the same way as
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
  images/    a png and the uv points of every split, a FITS cutout of the joint image of every field, and of the bands of a detection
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
| `imaging` | dirty image of both bands together; its brightest pixel is the source of the field; `uvmodelfit` there for the flux in each band; a boxed clean of what was detected, for the pictures |
| `catalog` | one row per field with its class, fluxes and spectral index, from imaging's records; summary plots |
| `association` | likelihood ratio of each detection against its Fermi source; every phase center against its ellipse |

A session imaged by an earlier version stops in the catalog step with a
message that says to rerun with `-f imaging`.

## Where each number comes from

The columns of `catalog/catalog_fields.ecsv`, the function that fills each,
and the CASA task behind it. `<band>` is `lower` or `upper`.

| column | function | CASA task |
|---|---|---|
| `ra`, `dec`, `offset_mas` | `imaging.joint_image` | `tclean` (niter=0) on both splits together, `imstat` for the brightest pixel, the image's own coordinates for its RA and Dec |
| `joint_snr`, `joint_rms` | `imaging.joint_image` | the same image, `imstat` |
| `<band>_rms` | `imaging.dirty_image` | `tclean` (niter=0) on the split of the band, `imstat` |
| `<band>_fit_flux`, `<band>_fit_east_mas`, `<band>_fit_north_mas` | `imaging.fit_bands`, `uvfit.fit_point` | `uvmodelfit` (point source, flux and position free), read back from its component list |
| `<band>_snr` | `catalog.fit_snr` | none: `<band>_fit_flux` over `<band>_rms` |
| `class`, `<band>_is_limit` | `catalog.classify`, `catalog.bands_that_count` | none: the two thresholds below |
| `<band>_flux`, `<band>_flux_err` | `catalog.band_cells`, `catalog.beam_corrected` | none: the fit, or the limit, over the primary beam |
| `<band>_pb` | `primarybeam.pb_gain` | none: Airy pattern of a 25 m dish |
| `alpha`, `alpha_err` | `catalog.spectral_index` | none: from the two fluxes |

### The two thresholds

Both are at the top of `brightpipe/classes.py`:

- `DETECT_SNR` (6): the brightest pixel of the joint image over its rms, for a
  field to have a source. A field with data in one band only is decided on the
  image of that band.
- `FIT_SNR` (5): the fitted flux of a band over the rms of that band, for the
  band to count. Two bands that count make a Dual-Band Detection, anything else
  with a source is a Single-Band Detection.

Change one and rerun with `-f catalog`, which takes half a minute: every field
is fitted whatever the thresholds are. `joint_snr`, `lower_snr` and `upper_snr`
are in the table for every imaged field, so a catalog made at a low threshold
can also be filtered afterward. A band that does not count keeps its fit in
`<band>_fit_flux`; its `<band>_flux` is then an upper limit, and `alpha` a limit
too.

Every image has 0.3 mas pixels (`imaging.CELL_MAS`), three across the finest
fringe the VLBA can give at these frequencies.

The association uses the 4FGL-DR3 positions and ellipses packaged in
`brightpipe/data/`; `fermi_catalog` in `config.json` names another release.
It also accounts for every scheduled phase center against the Fermi ellipse
it was selected for (`catalog/selection.ecsv`, `plots/12_fermi.png`) and draws
the likelihood ratio of each detection term by term
(`plots/12_associations.png`).

## Several sessions together

Once several sessions have run, `rollup` joins them. Run it in the folder that
holds the session folders; it reads every session whose catalog step is
complete, names the ones it leaves out, and writes everything into `rollup/`
there:

```
cd /data
<casa>/bin/python3 -m brightpipe.rollup [--lr <cutoff>]
```

```
rollup/
  summary.md           read this first: the sessions, the code and thresholds each
                       was made under, and the counts below
  phase_centers.fits   a row per scheduled phase center of every session, with a
                       source or without
  bands.fits           the catalog.ecsv of every session
  calibrators.fits     the calibrator check of every session
  sessions.fits        a row per session
  snr_hist.png         brightest and most negative pixel of every joint image
  shortlist.fits       with --lr: the sources whose likelihood ratio reaches the cutoff
  shortlist.pdf        with --lr: an overview, then a page per Fermi source
```

The cutoff has no built-in value: without `--lr` the two shortlist files are
not written. Each run first removes the files an earlier run left in the
folder, so it always holds one run.

`phase_centers.fits` is the table to test the detections with. Beside the
columns of a session's `catalog_fields.ecsv` it has, for every center, the
Fermi source its pointing was aimed at and whether the center lies inside or
outside that 95% ellipse, a `status` (`imaged`, or why there is no image),
where the brightest pixel of the joint image sat, the size of the search box
and of the beam, `repeat_of` where another row keeps the same place on the
sky, and the likelihood ratio of its source. `summary.md` counts from it: the
noise peaks of the fields with nothing found, the sources just over the
threshold, and how often a center has a source inside and outside its
ellipse. They are counts; nothing is fitted to them.

The catalog step records the two thresholds it ran under, and the rollup says
so when the sessions were not all made under the same pair or the same code.
A session cataloged before the thresholds were recorded shows them blank
until it is rerun with `-f catalog`.

## License

BSD 3-Clause, see `LICENSE`. The files in `brightpipe/data/` keep the terms
of their sources.

## Development note

The original pipeline was written by hand before LLM tools were in use. LLMs
have since been used to orchestrate some of the testing and analysis steps,
and to help with parts of the later development.
