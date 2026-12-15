"""
Reduction state for one session directory, in two files. state.json is the
run: which steps are complete, the calibration tables, the config they ran
under, what each step chose and what it ran with. reports/splits.json is
what was measured: a record per split (``ctx.sources``) and the source of
each field (``ctx.detections``).

Everything stored (``session_ms``, ``CalTable.table``, the ``sources``
entries) is relative to the session directory so a run can be moved;
``ctx.path(rel)`` makes a path absolute and ``ctx.ms`` is the session MS.
"""

import os
import json
from dataclasses import dataclass, asdict

from .config import Config, ALL_STEPS, RERUN_FROM
from . import layout
from . import schedule


def write_json(path, value, indent):
    """Write a JSON file whole: to a temporary name first, then renamed"""
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=indent)
    os.replace(tmp, path)


@dataclass
class CalTable:
    table: str          # session-relative path
    interp: str
    spwmap: list
    name: str


class PipelineContext:
    STATE_FILE = 'state.json'
    CONFIG_FILE = 'config.json'

    # what the steps record about the run, serialized under "state" in state.json
    STATE_KEYS = ('session_id', 'session_code', 'session_ms', 'observation', 'online_flags',
                  'gains', 'search', 'refant', 'sbd_scan', 'fringefit', 'bandpass', 'noise_ceiling',
                  'edges_flagged', 'flag_suggestions', 'association', 'durations',
                  'ran', 'inputs', 'field_subset')
    # what the steps measured, split by split and field by field: reports/splits.json
    SPLIT_KEYS = ('sources', 'detections')
    # keys of a split's record that no step writes or reads any more; dropped on load
    RETIRED_SPLIT_KEYS = ('pb_gain', 'match_peak', 'match_snr', 'match_neg_snr', 'match_pixel', 'match_offset_mas')

    def __init__(self, workdir, config=None, caltables=None, status=None, state=None):
        self.workdir = os.path.abspath(workdir)
        self.state_path = self.path(self.STATE_FILE)
        self.config_path = self.path(self.CONFIG_FILE)
        self.config = config if config is not None else Config()
        self.applied = self.config.to_dict()    # the config values the completed steps ran under
        self.caltables = caltables or []
        self.status = status or {}
        for key in self.STATE_KEYS + self.SPLIT_KEYS:
            setattr(self, key, None)
        for key, value in (state or {}).items():
            if key in self.STATE_KEYS or key in self.SPLIT_KEYS:    # a key this version does not keep is dropped on save
                setattr(self, key, value)
        if self.sources is None:
            self.sources = {}
        if self.durations is None:
            self.durations = {}
        if self.ran is None:
            self.ran = {}                       # step: when it finished and the software it ran under
        for subbands in self.sources.values():
            for record in subbands.values():
                for key in self.RETIRED_SPLIT_KEYS:
                    record.pop(key, None)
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
    def session_name(self):
        """The session in titles and tables: the code prepwork read from the
        data (BB435O), or the directory name before prepwork has run"""
        return self.session_code or os.path.basename(self.workdir)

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
        return self.field_subset is None or schedule.normalize(field) in self.field_subset

    # ------------------------------------------------------------------
    # step status
    def is_complete(self, name):
        return self.status.get(name, False)

    def mark_complete(self, name):
        self.status[name] = True
        live = self.config.to_dict()
        for key, step in RERUN_FROM.items():
            if step == name:                    # the step that uses this key has just run with its value
                self.applied[key] = live[key]
        self.save()

    def pending_config(self):
        """The config keys changed since the step that uses them ran: {key:
        that step}. A key whose step has not run yet, or that no step is
        tied to, is taken up here and is not pending."""
        pending = {}
        for key, value in self.config.to_dict().items():
            if self.applied.get(key) == value:
                continue
            step = RERUN_FROM.get(key)
            if step and self.is_complete(step):
                pending[key] = step
            else:
                self.applied[key] = value
        return pending

    def config_warning(self):
        """One line naming the pending config keys and the step to rerun
        from, or None when nothing is pending"""
        pending = self.pending_config()
        if not pending:
            return None
        first = min(pending.values(), key=ALL_STEPS.index)
        return (f'{self.CONFIG_FILE} changed after the steps that use it ran: {", ".join(pending)}; '
                f'completed steps used the old values, rerun with -f {first}')

    # ------------------------------------------------------------------
    # serialization
    def to_dict(self):
        state = {}
        for key in self.STATE_KEYS:
            state[key] = getattr(self, key)
        self.pending_config()                   # takes up the keys no completed step depends on
        return {
            'status': self.status,
            'caltables': [asdict(c) for c in self.caltables],
            'state': state,
            # the config values the completed steps ran under, to name what changed since
            'config_used': {'file': self.CONFIG_FILE, 'sha256': Config.from_dict(self.applied).digest(),
                            'values': self.applied},
        }

    def splits_dict(self):
        splits = {}
        for key in self.SPLIT_KEYS:
            splits[key] = getattr(self, key)
        return splits

    @classmethod
    def from_dict(cls, workdir, d, config=None, splits=None):
        caltables = []
        for c in d.get('caltables', []):
            caltables.append(CalTable(**c))
        state = dict(d.get('state', {}))
        if 'sources' not in state:              # a state.json written before 2026-12-10 holds the splits itself
            state.update(splits or {})
        ctx = cls(workdir, config=config, caltables=caltables,
                  status=d.get('status', {}), state=state)
        saved = d.get('config_used') or d.get('config') or {}      # 'config' until 2026-12-10
        if isinstance(saved.get('values'), dict):
            ctx.applied = Config.from_dict(saved['values']).to_dict()   # a retired key is dropped on the way
        warning = ctx.config_warning()
        if warning:
            print(f'[context] {warning}')
        return ctx

    # ------------------------------------------------------------------
    # load/save
    @classmethod
    def load(cls, workdir=None, restart=False):
        """Load the context for ``workdir`` (default: cwd); config.json is
        created from the defaults if absent. ``restart=True`` ignores an
        existing state.json and splits.json but keeps the config."""
        workdir = os.path.abspath(workdir or os.getcwd())
        config = Config.load_or_create(os.path.join(workdir, cls.CONFIG_FILE))
        path = os.path.join(workdir, cls.STATE_FILE)
        if restart or not os.path.exists(path):
            return cls(workdir, config=config)
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        splits = None
        splits_path = os.path.join(workdir, layout.SPLIT_REPORT)
        if os.path.exists(splits_path):
            with open(splits_path, encoding='utf-8') as f:
                splits = json.load(f)
        return cls.from_dict(workdir, d, config=config, splits=splits)

    def save(self):
        """Write splits.json, then state.json. The status goes last, so a run
        cut off between the two redoes a step and does not trust a stale one."""
        splits_path = self.path(layout.SPLIT_REPORT)
        if self.sources or self.detections is not None or os.path.exists(splits_path):
            os.makedirs(os.path.dirname(splits_path), exist_ok=True)
            write_json(splits_path, self.splits_dict(), indent=1)
        write_json(self.state_path, self.to_dict(), indent=2)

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
