"""
Reduction state for one session directory, kept in state.json.

Everything stored (``session_ms``, ``CalTable.table``, the ``sources``
entries) is relative to the session directory so a run can be moved;
``ctx.path(rel)`` makes a path absolute and ``ctx.ms`` is the session MS.
"""

import os
import json
from dataclasses import dataclass, asdict

from .config import Config, RERUN_FROM
from . import layout
from . import schedule


@dataclass
class CalTable:
    table: str          # session-relative path
    interp: str
    spwmap: list
    name: str


class PipelineContext:
    STATE_FILE = 'state.json'
    CONFIG_FILE = 'config.json'

    # what the steps record, serialized under "state" in state.json
    STATE_KEYS = ('session_id', 'session_code', 'session_ms', 'observation', 'online_flags',
                  'gains', 'search', 'refant', 'sbd_scan', 'fringefit', 'bandpass', 'noise_ceiling',
                  'edges_flagged', 'flag_suggestions', 'sources', 'durations', 'field_subset')

    def __init__(self, workdir, config=None, caltables=None, status=None, state=None):
        self.workdir = os.path.abspath(workdir)
        self.state_path = self.path(self.STATE_FILE)
        self.config_path = self.path(self.CONFIG_FILE)
        self.config = config if config is not None else Config()
        self.caltables = caltables or []
        self.status = status or {}
        for key in self.STATE_KEYS:
            setattr(self, key, None)
        self.sources = {}
        self.durations = {}
        for key, value in (state or {}).items():
            if key in self.STATE_KEYS:          # older files carried more; dropped on save
                setattr(self, key, value)
        self.fields = None                      # the schedule table, loaded on first use

    def __repr__(self):
        done = sum(self.status.values())
        cals = ','.join(c.name for c in self.caltables) or '-'
        return (f'<PipelineContext {os.path.basename(self.workdir)} '
                f'steps={done}/{len(self.status)} cals=[{cals}]>')

    # ------------------------------------------------------------------
    # paths
    def path(self, *parts):
        """Absolute path inside the session directory"""
        return os.path.join(self.workdir, *parts)

    @property
    def ms(self):
        """Absolute path to the session measurement set"""
        if self.session_ms is None:
            raise RuntimeError('ctx.session_ms is not set; run importdata first')
        return self.path(self.session_ms)

    # ------------------------------------------------------------------
    # field roles, from the key file prepwork parsed
    def schedule(self):
        """The schedule table: in memory when prepwork just parsed it, else
        loaded once from prepwork's schedule.json. Never written to state.json."""
        if self.fields:
            return self.fields
        if os.path.exists(self.path(layout.SCHEDULE)):
            with open(self.path(layout.SCHEDULE), encoding='utf-8') as f:
                self.fields = json.load(f)['fields']
            return self.fields
        raise RuntimeError(f'no schedule loaded; run prepwork first (it parses the '
                           f'session\'s <exp>_mpc.key into {layout.SCHEDULE})')

    def role(self, name):
        """'science', 'amp_cal' or 'phase_cal'; None for a field the schedule
        does not know. config.field_roles overrides."""
        return schedule.role_of(self.schedule(), name, self.config.field_roles)

    def is_science(self, name):
        return self.role(name) == schedule.SCIENCE

    def is_calibrator(self, name):
        return self.role(name) in schedule.CAL_ROLES

    def field_info(self, name):
        """The schedule row for a field, or None"""
        return schedule.info_of(self.schedule(), name)

    def wanted(self, field):
        """False when a field subset is active and this field is not in it"""
        return self.field_subset is None or field in self.field_subset

    # ------------------------------------------------------------------
    # step status
    def is_complete(self, name):
        return self.status.get(name, False)

    def mark_complete(self, name):
        self.status[name] = True
        self.save()

    # ------------------------------------------------------------------
    # serialization
    def to_dict(self):
        state = {}
        for key in self.STATE_KEYS:
            state[key] = getattr(self, key)
        return {
            'status': self.status,
            'caltables': [asdict(c) for c in self.caltables],
            'state': state,
            # the config the status was produced under, to name what changed
            'config': {'file': self.CONFIG_FILE, 'sha256': self.config.digest(),
                       'values': self.config.to_dict()},
        }

    @classmethod
    def from_dict(cls, workdir, d, config=None):
        caltables = []
        for c in d.get('caltables', []):
            c.pop('enabled', None)             # older state files
            caltables.append(CalTable(**c))
        ctx = cls(workdir, config=config, caltables=caltables,
                  status=d.get('status', {}), state=d.get('state', {}))
        saved = d.get('config', {})
        if saved.get('sha256') and saved['sha256'] != ctx.config.digest():
            ctx.report_config_change(saved.get('values'))
        return ctx

    def report_config_change(self, old_values):
        """Say which keys changed since the last save and where to rerun from"""
        changed = []
        if isinstance(old_values, dict):
            for key, value in self.config.to_dict().items():
                if old_values.get(key) != value:
                    changed.append(key)
        steps = self.config.steps
        rerun = [RERUN_FROM[k] for k in changed if k in RERUN_FROM and RERUN_FROM[k] in steps]
        line = f'[context] {self.CONFIG_FILE} changed since {self.STATE_FILE} was saved'
        if changed:
            line += f': {", ".join(changed)}'
        if rerun:
            first = min(rerun, key=steps.index)
            line += f'; completed steps used the old values, rerun with -f {first}'
        print(line)

    # ------------------------------------------------------------------
    # load/save
    @classmethod
    def load(cls, workdir=None, restart=False):
        """Load the context for ``workdir`` (default: cwd); config.json is
        created from the defaults if absent. ``restart=True`` ignores an
        existing state.json but keeps the config."""
        workdir = os.path.abspath(workdir or os.getcwd())
        config = Config.load_or_create(os.path.join(workdir, cls.CONFIG_FILE))
        path = os.path.join(workdir, cls.STATE_FILE)
        if restart or not os.path.exists(path):
            return cls(workdir, config=config)
        with open(path, encoding='utf-8') as f:
            return cls.from_dict(workdir, json.load(f), config=config)

    def save(self):
        tmp = self.state_path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2)
        os.replace(tmp, self.state_path)

    # ------------------------------------------------------------------
    # calibration tables
    def register(self, caltable):
        self.caltables = [c for c in self.caltables if c.name != caltable.name]
        self.caltables.append(caltable)
        self.save()

    def drop_caltables(self, names):
        """Forget the registered tables called ``names`` (a rerun from the
        step that solves them starts without their old versions)"""
        self.caltables = [c for c in self.caltables if c.name not in names]
        self.save()

    def apply_args(self, include=None):
        """gaintable/interp/spwmap kwargs for the registered tables in
        registration order; ``include`` names the ones a solve wants, and
        every name must be registered."""
        chosen = self.caltables
        if include is not None:
            have = [c.name for c in self.caltables]
            missing = [n for n in include if n not in have]
            if missing:
                raise RuntimeError(f'caltables {missing} are not registered; '
                                   f'rerun the step that solves them')
            chosen = [c for c in self.caltables if c.name in include]
        return dict(
            gaintable=[self.path(c.table) for c in chosen],
            interp=[c.interp for c in chosen],
            spwmap=[c.spwmap for c in chosen]
        )
