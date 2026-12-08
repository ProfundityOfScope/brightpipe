# brightpipe

A CASA pipeline for the BrightOnes VLBA survey (project BB435): phase-referenced
snapshots of VLASS sources inside Fermi error ellipses, 16 sessions of about
60 fields each. One session directory in, calibrated splits, images,
detection tables and diagnostic plots out. The intended amount of human work
per session is reading `summary.md` and the plots, maybe adding a flag line
to `config.json`, and rerunning once.

## Install and run

Monolithic CASA 6.7 (its Python 3.12); numpy, astropy and matplotlib come
with it. PyBDSF is optional (the catalog step fits detections with it when
present).

```
<casa>/bin/python3 -m pip install -e .
cd /data/BB435O                       # the .idifits files and the <exp>_mpc.key sit here
<casa>/bin/python3 -m brightpipe.pipeline .                 # run every step not yet complete
<casa>/bin/python3 -m brightpipe.pipeline . -f flagging     # rerun from a step (later products are dropped first)
<casa>/bin/python3 -m brightpipe.pipeline . -r              # ignore state.json, keep config.json
<casa>/bin/python3 -m brightpipe.pipeline . --fields P211P00,P274P00   # splits, images, catalog for a few fields
<casa>/bin/python3 -m brightpipe.plots . [plot names]       # remake diagnostic plots
<casa>/bin/python3 -m brightpipe.rollup out/ /data/BB435*   # one table set for several sessions
<casa>/bin/python3 -m brightpipe.association /data/BB435O 4FGL.fits [--selected sources.fits]
                                                            # Fermi association of the candidates; every phase centre against its ellipse
python -m brightpipe.idi file.idifits                       # what a FITS-IDI file carries
python -m brightpipe.schedule bb435o_mpc.key                # what the key file says
python tests/check.py                                       # the CASA-free checks
```

Interactive use is the same objects: `ctx = PipelineContext.load('/data/BB435O')`,
then `from brightpipe.steps import bandpass; bandpass.run(ctx)`.

## A session directory

```
BB435O/
  config.json  state.json  summary.md
  input/     idifits files and the sched key, staged by prepwork and never touched again
  ms/        obs.ms and its flag versions (regenerable from input/)
  cal/       calibration tables
  reports/   flagreport.json, flag_suggestions.txt, schedule.json, calibratorsearch_report.txt, ...
  plots/     calibration diagnostics and the catalog plots, <nn>_<plot>.png by the step that first makes each
  logs/      one CASA log per run
  splits/    <field>_<subband>.ms, deletable once imaged
  images/    <field>_<subband>.png for every split; .fits cutouts for cleaned ones
  catalog/   catalog_fields.csv, catalog.csv, calibrators.csv, imaging_summary.txt;
             associations.csv and selection.csv from the association
```

`input/` is the only directory never deleted; `ms/` and `splits/` are the
heavy regenerables. Everything written into `state.json` is relative to the
session directory, so it can be moved.

## config.json

Written from the defaults in `brightpipe/config.py` on the first run. The
per-session keys are `manual_flags` (flagdata list-mode lines; the pipeline
suggests candidates in `reports/flag_suggestions.txt`), `field_roles`,
`tsys_missing_ok`, `gain_antab`, `refant` and `sbd_scan`; `steps` lists what
runs; the rest describes the data layout. Every settled choice is a constant
at the top of the step that uses it. When a key changes, the next run says
which step to rerun from.

## Steps

| step | does | leaves |
|---|---|---|
| `prepwork` | checks the IDI files (Tsys and gain curve per antenna, every source explained by the key) and stages them | `reports/idi_tables.json`, `schedule.json` |
| `importdata` | one raw MS from all files, PHASE_CAL dropped, schedule check, online flags, averaging to 64 channels and 2 s, raw MS deleted | `ms/obs.ms`, flag version `Original` |
| `fixgains` | per-spw DPFU from the ANTAB into the MS GAIN_CURVE table | `reports/gaincurve.txt` |
| `flagging` | quack, `manual_flags`, tfcrop | flag versions `quack`, `manual`, `tfcrop` |
| `apriorical` | accor, gain curve, Tsys; writes the flag suggestions | `cal/cal.{acc,gcal,tsys}`, `reports/flag_suggestions.txt` |
| `calibratorsearch` | reference antenna and delay scan by trying every interior calibrator scan; the instrumental delay | `cal/cal.sbd`, `reports/calibratorsearch_report.txt` |
| `globalfringefit` | fringe fit on every calibrator scan, per subband with spws combined, applied with linear interpolation in time | `cal/cal.gff` |
| `bandpass` | bandpass on the amplitude-calibrator scans every antenna has solutions for; edge flags; ACSCL | `cal/cal.{bps,acscl}`, flag version `edges` |
| `applysplit` | applycal, light rflag, one split per field and subband with its noise and coherence numbers | `splits/`, flag versions `applycal`, `postcal` |
| `imaging` | natural dirty image at a cell set by the measured PSF beam, peak statistic, boxed clean above 5 sigma | `images/`, per-split numbers in `state.json` |
| `catalog` | PyBDSF on detections, the two bands paired per field with a class, candidates clustered, calibrator quality, summary plots | `catalog/`, `plots/11_{detections,band_offsets,peak_positions,rms_check,snr_hist}.png` |

The association is run by hand after the steps. Beside the likelihood ratios
it accounts for the phase centres: `catalog/selection.csv` and
`plots/12_fermi.png` show every scheduled centre in or out of the Fermi 95%
ellipse it was selected for, whether its correlator file is in the data, and,
with `--selected` (the selection's own table of VLASS sources), the selected
sources that were given no phase centre.

Each step module declares `REQUIRES` (steps it needs), `CALTABLES` and
`FLAG_STAGES` (what it produces, dropped on a rerun from it) and, for a
solve, `APPLIED` (the tables under it). Every step that reads the MS restores
a named flag version first, so reruns are repeatable.

## Conventions

- Flags go through CASA tasks, never through writes to the FLAG column. The
  one table-tool write is the GAIN_CURVE subtable, printed before and after.
- Never duplicate the MS.
- Fetch from NRAO servers sparingly.
