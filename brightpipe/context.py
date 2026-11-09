"""
Reduction state for one working directory.

Path convention: everything stored in ``state.json`` (``session_ms``,
``CalTable.table``, the ``sources`` entries) is *relative to the workdir*,
so a run can be moved or loaded from elsewhere. Resolve to an absolute path
with ``ctx.path(rel)`` whenever a path is handed to CASA or the filesystem;
``ctx.ms`` does that for the session measurement set.
"""

import os
import json
from dataclasses import dataclass, asdict

from .config import Config
from . import schedule


@dataclass
class CalTable:
    table: str          # workdir-relative path
    interp: str
    spwmap: list
    name: str
    enabled: bool = True


class PipelineContext:
    STATE_FILE = 'state.json'
    CONFIG_FILE = 'config.json'

    # attributes that are not free-form reduction state
    _RESERVED = {'workdir', 'state_path', 'config_path', 'config',
                 'caltables', 'status', 'fields'}

    def __init__(self, workdir, config=None, caltables=None, status=None,
                 extra=None):
        self.workdir = os.path.abspath(workdir)
        self.state_path = self.path(self.STATE_FILE)
        self.config_path = self.path(self.CONFIG_FILE)
        self.config = config if config is not None else Config()
        self.caltables = caltables or []
        self.status = status or {}
        # free form reduction state the steps read/write
        self.__dict__.update(extra or {})

    def __repr__(self):
        done = sum(self.status.values())
        total = len(self.status)
        cals = ','.join(c.name for c in self.caltables) or '-'
        ms = getattr(self, 'session_ms', None) or '-'
        return (f'<PipelineContext {os.path.basename(self.workdir)} '
                f'steps={done}/{total} ms={os.path.basename(str(ms))} '
                f'cals=[{cals}]>')

    # ------------------------------------------------------------------
    # paths
    def path(self, *parts):
        """Absolute path inside the workdir"""
        return os.path.join(self.workdir, *parts)

    def relpath(self, path):
        """Workdir-relative form of a path, for storing in state"""
        return os.path.relpath(path, self.workdir)

    @property
    def ms(self):
        """Absolute path to the session measurement set"""
        rel = getattr(self, 'session_ms', None)
        if rel is None:
            raise RuntimeError('ctx.session_ms is not set; run importdata first')
        return self.path(rel)

    # ------------------------------------------------------------------
    # field roles, from the schedule prepwork parsed out of the <exp>_mpc.key
    def _fields(self):
        """The schedule table: in memory if set (tests, or just parsed by
        prepwork), else loaded once from ``schedule_file`` (workdir-relative
        path to prepwork's schedule.json). Never written to state.json."""
        fields = self.__dict__.get('fields')
        if fields:
            return fields
        rel = getattr(self, 'schedule_file', None) or 'work/support/schedule.json'
        if os.path.exists(self.path(rel)):
            with open(self.path(rel), encoding='utf-8') as f:
                fields = json.load(f)['fields']
            self.fields = fields
            return fields
        raise RuntimeError('no schedule loaded; run prepwork first (it parses the '
                           'session\'s <exp>_mpc.key into work/support/schedule.json)')

    def role(self, name):
        """'science', 'amp_cal' or 'phase_cal'; None for a field the schedule
        does not know. Names compare case-insensitively, whitespace stripped;
        ``config.field_roles`` overrides."""
        return schedule.role_of(self._fields(), name, self.config.field_roles)

    def is_science(self, name):
        return self.role(name) == schedule.SCIENCE

    def is_calibrator(self, name):
        return self.role(name) in schedule.CAL_ROLES

    def field_info(self, name):
        """The schedule row for a field (pointing, position, vlass, offset,
        duplicate_of), or None"""
        return schedule.info_of(self._fields(), name)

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
        extra = {k: v for k, v in self.__dict__.items()
                 if k not in self._RESERVED}
        return {
            'status': self.status,
            'caltables': [asdict(c) for c in self.caltables],
            'state': extra,
            # fingerprint of the config the saved status was produced under
            'config': {
                'file': self.CONFIG_FILE,
                'sha256': self.config.digest(),
            },
        }

    @classmethod
    def from_dict(cls, workdir, d, config=None):
        ctx = cls(
            workdir,
            config=config,
            caltables=[CalTable(**c) for c in d.get('caltables', [])],
            status=d.get('status', {}),
            extra=d.get('state', {})
        )
        ref = d.get('config')
        if isinstance(ref, dict) and 'sha256' in ref:
            if ref['sha256'] != ctx.config.digest():
                print(f'[context] {ref.get("file", cls.CONFIG_FILE)} has '
                      f'changed since {cls.STATE_FILE} was last saved; '
                      f'completed steps used the old values')
        return ctx

    def config_changed_on_disk(self):
        """True if config.json now differs from the config in memory"""
        return Config.load(self.config_path).digest() != self.config.digest()

    # ------------------------------------------------------------------
    # load/save
    @classmethod
    def load(cls, workdir=None, restart=False, base_config=None):
        """
        Load the context for ``workdir`` (default: cwd).

        ``config.json`` is created there if absent (see
        ``Config.load_or_create``). ``restart=True`` ignores any existing
        ``state.json`` but keeps the config.
        """
        workdir = os.path.abspath(workdir or os.getcwd())
        config = Config.load_or_create(
            os.path.join(workdir, cls.CONFIG_FILE), base=base_config)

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
    def register(self, caltable: CalTable):
        self.caltables = [c for c in self.caltables if c.name != caltable.name]
        self.caltables.append(caltable)
        self.save()

    def apply_args(self, exclude=(), include=None):
        """gaintable/interp/spwmap kwargs for the enabled tables, in order"""
        sel = [c for c in self.caltables
               if c.enabled and c.name not in exclude
               and (include is None or c.name in include)]
        return dict(
            gaintable=[self.path(c.table) for c in sel],
            interp=[c.interp for c in sel],
            spwmap=[c.spwmap for c in sel]
        )

    # ------------------------------------------------------------------
    # conveniences
    def summary(self):
        return json.dumps(self.to_dict(), indent=2)
