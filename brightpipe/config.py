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
import importlib.util
from dataclasses import dataclass, field, fields, asdict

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
    'subbands': 'importdata',
    'chan_avg': 'importdata',
    'time_avg': 'importdata',
    'online_flag_spw': 'importdata',
    'fermi_catalog': 'association',
}


@dataclass
class Config:
    # Steps, in run order. Remove one to stop before it.
    steps: list[str] = field(default_factory=lambda: list(ALL_STEPS))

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

    # --- How the data are laid out and averaged at import ---
    subbands: dict[str, str] = field(default_factory=lambda: {'lower': '0~3', 'upper': '4~7'})
    # 2 MHz channels and 2 s integrations put the 10%-smearing radius near 3",
    # enough for the search box (imaging.BOX_ARCSEC); widening the box much
    # beyond that means reducing these and re-importing.
    chan_avg: int = 32               # 2048 -> 64 channels
    time_avg: str = '2s'             # 0.25 s -> 2 s
    # Online-flag reasons that only hit some spws: synthesizer 1 drives the
    # 8.4 GHz LO = spw 4-7 in this setup (sched .sum: 'VLBA Synth= 8.4 3.6 8.4').
    online_flag_spw: dict[str, str] = field(default_factory=lambda: {
        'Syn 1 out of lock': '4~7',
        'Syn 2 out of lock': '0~3',
    })

    def validate(self) -> 'Config':
        """Raise if this config cannot run"""
        if not self.steps:
            raise ValueError('config.steps is empty')
        for name in self.steps:
            if importlib.util.find_spec(f'brightpipe.steps.{name}') is None:
                raise ValueError(f'unknown step {name!r} in config.steps')
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """sha256 of the values, independent of key order and whitespace"""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':')).encode('utf-8')
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, d: dict) -> 'Config':
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise KeyError(f'unknown config keys: {unknown}')
        return cls(**d)

    @classmethod
    def load(cls, path: str) -> 'Config':
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(json.load(f))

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
