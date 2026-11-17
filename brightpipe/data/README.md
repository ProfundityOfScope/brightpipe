# brightpipe/data

Files the pipeline reads. Nothing here is session output.

- `VLBA_7GHZ_GAINS.ANTAB`: NRAO's VLBA gain file for the 6 cm receiver,
  valid 2020-02-11 to 2023-04-05. Two `GAIN` groups per antenna
  (3900-5999.9 MHz and 6000-8000 MHz), flat curves (`POLY=1.0`),
  `DPFU=<R>,<L>`. `fixgains` writes its values into the MS `GAIN_CURVE`
  subtable; `config.gain_antab` points at another file when a session
  needs one.
- `bb435c_tsys.antab`: TSYS-only ANTAB for BB435C, extracted from NRAO's
  `cal.vlba` with `python -m brightpipe.gains trim-tsys`. Nine antennas (no HN), eight
  IFs in the order 4176, 4304, 4432, 4560, 7440, 7568, 7696, 7824 MHz,
  RCP. BB435C's IDI files carry no Tsys table; this is appended to them by
  hand with `casavlbitools.fitsidi.append_tsys` before the pipeline runs.
