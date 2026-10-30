"""
Per-run configuration.

Every workdir gets its own ``config.json``. The first time
``PipelineContext.load()`` runs in a directory without one, it is created
from the defaults below (or cloned from a base config file, see
``Config.load_or_create``). Edit that file to tune a run; the dataclass
defaults are only the template.

Any field whose value is ``None`` is treated as "must be filled in", and
``validate()`` refuses to run the pipeline until it is set. Use None as the
default for anything that has to be decided per session.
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
    # --- Must be set per session ---
    # The NRAO-appended gain curves are bad for most sessions and BB435C
    # also lacks Tsys; both are fixed by hand on the idifits files from the
    # corrected ANTAB. Set this to true once that is done. The pipeline will
    # not import until it is. prepwork's table report shows what is there.
    antab_fixed: bool | None = None

    # --- Steps, in run order. Insert/remove per run. ---
    steps: list[str] = field(default_factory=lambda: [
        'prepwork',
        'importdata',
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
    science_prefix: str = 'P'        # field names starting with this are targets
    field_root_len: int = 4          # 'P173P00' -> 'P173'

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

    # --- Calibration ---
    cal_smooth_time: float = 1800.0  # smoothcal window for accor/acscl (s)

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
    # Field conventions
    def is_science_field(self, name: str) -> bool:
        return name.startswith(self.science_prefix)

    def field_root(self, name: str) -> str:
        return name[:self.field_root_len]

    # ------------------------------------------------------------------
    # Validation
    def require_antab_fixed(self) -> None:
        """Refuse to proceed until the hand-applied ANTAB fixes are attested"""
        if self.antab_fixed is not True:
            raise ValueError(
                'config.antab_fixed is not true. The gain-curve / Tsys fixes '
                'are applied to the idifits files by hand; set '
                '"antab_fixed": true in config.json once that is done for '
                'this session (prepwork writes work/support/idi_tables.json '
                'to check against).')

    def validate(self) -> 'Config':
        """Raise if this config is not ready to run a pipeline with."""
        missing = [f.name for f in fields(self)
                   if getattr(self, f.name) is None]
        if missing:
            raise ValueError(
                f'config fields must be filled in before running: {missing}')
        self.require_antab_fixed()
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
