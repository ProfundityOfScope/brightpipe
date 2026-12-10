"""
Per-session configuration: one config.json per session directory, written
from these defaults the first time the pipeline runs there. A session
normally only needs manual_flags, field_roles or tsys_missing_ok; every
settled choice lives as a constant in the step that uses it.
"""

from __future__ import annotations

import os
import json
import hashlib
from dataclasses import dataclass, field, fields, asdict

# The steps, in run order: each is brightpipe/steps/<name>.py with a run(ctx). Every session runs
# all of them; the list is not a session's to change (it left config.json on 2026-12-10).
ALL_STEPS = ['prepwork', 'importdata', 'fixgains', 'flagging', 'apriorical',
             'calibratorsearch', 'globalfringefit', 'bandpass', 'applysplit',
             'imaging', 'catalog', 'association']

# which step a changed key invalidates; load() names it when config.json changed
RERUN_FROM = {
    'manual_flags': 'flagging',
    'field_roles': 'prepwork',
    'tsys_missing_ok': 'prepwork',
    'gain_antab': 'fixgains',
    'refant': 'calibratorsearch',
    'sbd_scan': 'calibratorsearch',
    'fermi_catalog': 'association',
}

# keys an older config.json carries that are constants in the code now, with
# the value each had; load() drops them, and refuses any other value
RETIRED = {'subbands': {'lower': '0~3', 'upper': '4~7'},
           'chan_avg': 32,
           'time_avg': '2s',
           'online_flag_spw': {'Syn 1 out of lock': '4~7', 'Syn 2 out of lock': '0~3'}}


@dataclass
class Config:
    # --- Per-session decisions ---
    # flagdata list-mode commands applied by `flagging` after quack, e.g.
    # "mode='manual' antenna='BR&&*' spw='4~7' timerange='...' reason='LO fault'".
    # Use 'X&&*' to include the autocorrelations (accor reads them).
    # reports/flag_suggestions.txt offers candidate lines after `apriorical`.
    manual_flags: list[str] = field(default_factory=list)
    # A field's role when the key file gets it wrong: {"1456+415": "science"}.
    field_roles: dict[str, str] = field(default_factory=dict)
    # Antennas scheduled but never observed, so a missing Tsys is no error.
    tsys_missing_ok: list[str] = field(default_factory=list)
    # ANTAB gain file for fixgains; None = brightpipe/data/VLBA_7GHZ_GAINS.ANTAB.
    gain_antab: str | None = None
    # Reference antenna and instrumental-delay scan; None = calibratorsearch picks.
    refant: str | None = None
    sbd_scan: int | None = None
    # Fermi catalog FITS for the association (another release: 4FGL-DR4, 5FGL);
    # None = brightpipe/data/fermi_4fgl_dr3.fits. It needs the columns
    # Source_Name, RAJ2000, DEJ2000 and Conf_95_SemiMajor, _SemiMinor, _PosAng.
    fermi_catalog: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """sha256 of the values, independent of key order and whitespace"""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> 'Config':
        d = dict(d)
        d.pop('steps', None)                    # the list an older config.json carries; ALL_STEPS is what runs
        for key, value in RETIRED.items():
            if key not in d:
                continue
            given = d.pop(key)
            if given != value:
                raise ValueError(f'config key {key!r} is a constant in the code now ({value!r}); '
                                 f'this file has {given!r}')
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise KeyError(f'unknown config keys: {unknown}')
        return cls(**d)

    @classmethod
    def load(cls, path: str) -> 'Config':
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if 'steps' in d and d['steps'] != ALL_STEPS:
            print(f"[config] {os.path.basename(path)} lists {len(d['steps'])} steps; the list is no longer read "
                  f'and all {len(ALL_STEPS)} steps run. Delete the "steps" key to silence this.')
        return cls.from_dict(d)

    def save(self, path: str) -> None:
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, path)

    @classmethod
    def load_or_create(cls, path: str) -> 'Config':
        """Load ``path``, writing it from the defaults first if it is missing"""
        if os.path.exists(path):
            return cls.load(path)
        cfg = cls()
        cfg.save(path)
        print(f'[config] wrote {os.path.basename(path)} from defaults')
        return cfg
