# brightpipe

A CASA pipeline for the BrightOnes VLBA survey (project BB435): phase-referenced
snapshots of VLASS sources inside Fermi error ellipses, 16 sessions of about
60 fields each. One session directory goes in; calibrated splits, images,
detection tables and diagnostic plots come out. The human work per session is
meant to be reading `summary.md` and the plots, perhaps adding a flag line to
`config.json`, and rerunning once.

## Install and run

Needs monolithic CASA 6.7 and its Python 3.12. PyBDSF is optional; the
catalog step fits detections with it when present.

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
  images/    a png for every split, FITS cutouts for the cleaned ones
  catalog/   field, source and calibrator tables (ECSV: units and column descriptions in each header)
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
| `imaging` | dirty images, peak statistic, one source per field looked for in both bands, boxed clean above 5 sigma |
| `catalog` | PyBDSF on detections, one row per field with its class from the two bands, summary plots |
| `association` | likelihood ratio of each detection against its Fermi source; every phase center against its ellipse |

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
