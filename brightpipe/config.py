"""
Per-run configuration.

Every workdir gets its own ``config.json``. The first time
``PipelineContext.load()`` runs in a directory without one, it is created
from the defaults below (or cloned from a base config file, see
``Config.load_or_create``). Edit that file to tune a run; the dataclass
defaults are only the template.

Fields whose default is ``None`` and that must be decided per session make
``validate()`` refuse to run until set; currently none are, ``gain_antab``
being optional (None means the packaged NRAO file).
"""

from __future__ import annotations

import os
import json
import shutil
import hashlib
import importlib.util
from dataclasses import dataclass, field, fields, asdict

BASE_CONFIG_ENV = 'BRIGHTPIPE_BASE_CONFIG'


@dataclass
class Config:
    # --- Inputs the files must carry (prepwork stops if they don't) ---
    # Antennas scheduled but never observed may lack Tsys without it mattering;
    # list them here so prepwork does not stop on them (e.g. ["KP"] for BB435S).
    tsys_missing_ok: list[str] = field(default_factory=list)
    # ANTAB gain file for fixgains; None = the NRAO file packaged in data/.
    gain_antab: str | None = None

    # --- Steps, in run order. Insert/remove per run. ---
    steps: list[str] = field(default_factory=lambda: [
        'prepwork',
        'importdata',
        'fixgains',
        'flagging',
        'apriorical',
        'calibratorsearch',
        'globalfringefit',
        'bandpass',
        # 'applysplit', 'imaging', 'sourcefitting' are still off by default
    ])

    # --- Observation layout ---
    subbands: dict[str, str] = field(
        default_factory=lambda: {'lower': '0~3', 'upper': '4~7'})
    # Field roles (science / amp_cal / phase_cal) come from the session's
    # <exp>_mpc.key, parsed by prepwork (brightpipe/schedule.py). Override a
    # field here if the key gets it wrong, e.g. {"1456+415": "science"}.
    field_roles: dict[str, str] = field(default_factory=dict)

    # --- Online flags (FLAG_CMD, applied to the raw MS before averaging) ---
    apply_online_flags: bool = True
    # REASON substrings (case-insensitive) that only affect some spws, e.g. a
    # synthesizer losing lock: Synth 1 drives the 8400 MHz LO = IF B = spw 4-7
    # in this setup (sched .sum: 'VLBA Synth= 8.4 3.6 8.4'). Others apply to
    # every spw, as written.
    online_flag_spw: dict[str, str] = field(default_factory=lambda: {
        'Syn 1 out of lock': '4~7',
        'Syn 2 out of lock': '0~3',
    })

    # --- Averaging at import ---
    # These cap the usable search radius for good: 2 MHz channels and 2 s
    # integrations put the 10%-smearing radius near 3". Fine for the +/-1"
    # imaging box; widening target_fov_mas much beyond that means reducing
    # these and re-importing.
    chan_avg: int = 32               # 2048 -> 64 channels
    time_avg: str = '2s'             # 0.25s -> 2s

    # --- Fringe fitting ---
    search_minsnr: float = 10.0      # SBD search and solve
    gff_minsnr: float = 5.0          # global fringe fit
    core_ants: list[str] = field(
        default_factory=lambda: ['FD', 'PT', 'KP', 'LA'])
    fallback_ants: list[str] = field(
        default_factory=lambda: ['FD', 'PT', 'KP', 'LA', 'OV', 'NL', 'HN'])
    # --- Flagging ---
    # flagdata list-mode commands applied by the flagging step after quack,
    # e.g. ["mode='manual' antenna='BR&&*' spw='4~7' reason='LOIF, ops log'"].
    # Use 'X&&*' to include the autocorrelations (accor reads them); a bare
    # antenna='X' flags cross-correlations only.
    manual_flags: list[str] = field(default_factory=list)

    # --- Calibration ---
    cal_smooth_time: float = 1800.0  # smoothcal window for accor/acscl (s)
    # Optional [min, max] in K: Tsys solutions outside it are flagged in the
    # Tsys caltable so applycal drops the data they would scale. Off by
    # default (2026-11-08): a hot receiver is still a measurement and is
    # handled by the amplitude scale and the weights; faulty IFs are judged
    # from the ops log and the accor/Tsys plots and go in manual_flags.
    tsys_clip: list | None = None

    # --- Imaging ---
    max_flag_frac: float = 0.90      # skip imaging above this
    beam_factor: float = 0.75        # beam ~ beam_factor * lambda / B_max
    pixels_per_beam: int = 5         # cell = beam / pixels_per_beam
    target_fov_mas: float = 2000.0   # science image FOV (+/- 1 arcsec)
    cal_imsize: int = 320
    imaging_params: dict = field(default_factory=lambda: {
        'deconvolver': 'hogbom',
        'weighting': 'briggs',
        'robust': 0.5,
        'niter': 1000,
        'nsigma': 6,
        'interactive': False,
    })

    # --- Source fitting ---
    bdsf_thresh_isl: float = 5.0
    bdsf_thresh_pix: float = 5.0

    # ------------------------------------------------------------------
    # Validation
    def validate(self) -> 'Config':
        """Raise if this config is not ready to run a pipeline with."""
        optional_none = {'gain_antab', 'tsys_clip'}
        missing = [f.name for f in fields(self)
                   if getattr(self, f.name) is None and f.name not in optional_none]
        if missing:
            raise ValueError(
                f'config fields must be filled in before running: {missing}')
        if not self.steps:
            raise ValueError('config.steps is empty')
        for name in self.steps:
            if importlib.util.find_spec(f'brightpipe.steps.{name}') is None:
                raise ValueError(f'unknown step {name!r} in config.steps')
        return self

    # ------------------------------------------------------------------
    # IO
    def to_dict(self) -> dict:
        return asdict(self)

    def digest(self) -> str:
        """sha256 of the canonical JSON form of the current values.

        Independent of key order and whitespace in config.json, so it only
        changes when a value does. Stored in state.json to detect edits made
        after steps were run.
        """
        blob = json.dumps(self.to_dict(), sort_keys=True,
                          separators=(',', ':')).encode('utf-8')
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
    def load_or_create(cls, path: str, base: str | None = None) -> 'Config':
        """
        Load ``path``; if it does not exist, create it first.

        A new config is cloned from ``base`` (a path to another config.json,
        defaulting to ``$BRIGHTPIPE_BASE_CONFIG``) when that is set and
        exists, otherwise written from the dataclass defaults.
        """
        if os.path.exists(path):
            return cls.load(path)

        base = base or os.environ.get(BASE_CONFIG_ENV)
        if base and os.path.exists(base):
            shutil.copyfile(base, path)
            print(f'[config] wrote {path} cloned from {base}')
            return cls.load(path)

        cfg = cls()
        cfg.save(path)
        print(f'[config] wrote {path} from defaults')
        return cfg
