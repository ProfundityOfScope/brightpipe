"""
Flag versions on the MS and the flag report (one entry per stage) under
reports/, plus the probe that reports what a calibration would flag.
"""

import os
import json

import casatasks as ctasks

from . import layout

FLAG_REPORT = layout.FLAG_REPORT

def flag_versions(vis):
    """Names of the flag versions saved for an MS"""
    listing = ctasks.flagmanager(vis=vis, mode='list') or {}
    names = []
    for key, entry in listing.items():
        if isinstance(key, int):
            names.append(entry['name'])
    return names

def save_flags(vis, version):
    """Save the current flags as ``version``, replacing one of that name
    (flagmanager would otherwise keep it as ``<version>.old.<time>``)."""
    if version in flag_versions(vis):
        ctasks.flagmanager(vis=vis, mode='delete', versionname=version)
    ctasks.flagmanager(vis=vis, mode='save', versionname=version)

def restore_flags(vis, version):
    """Put the MS flags back to the saved ``version``"""
    if version not in flag_versions(vis):
        raise RuntimeError(f'{os.path.basename(vis)} has no flag version {version!r}; '
                           f'rerun the step that saves it')
    ctasks.flagmanager(vis=vis, mode='restore', versionname=version)

def flag_summary(vis: str) -> dict:
    """Current flag fractions of the cross-correlations of the whole MS (the
    splits and images hold nothing else)"""
    s = ctasks.flagdata(vis=vis, mode='summary', antenna='*&*')
    return {
        'total': float(s['flagged']/s['total']),
        'antenna': {str(k): float(v['flagged']/v['total'])
                    for k, v in s['antenna'].items()},
        'spw': {str(k): float(v['flagged']/v['total'])
                for k, v in s['spw'].items()},
        'scan': {str(k): float(v['flagged']/v['total'])
                 for k, v in s.get('scan', {}).items()},
        'field': {str(k): float(v['flagged']/v['total'])
                  for k, v in s.get('field', {}).items()},
    } if s else {}

def _read_flag_report(path):
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding='utf-8') as f:
            history = json.load(f)
        return history if isinstance(history, list) else []
    except (json.JSONDecodeError, ValueError):
        return []

def _write_flag_history(path, history):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)
    os.replace(tmp, path)

def drop_flag_stages(ctx, stages):
    """Remove earlier report entries for ``stages`` (a step about to rerun
    calls this so the history stays one entry per stage)."""
    path = ctx.path(FLAG_REPORT)
    history = [e for e in _read_flag_report(path) if e.get('stage') not in set(stages)]
    _write_flag_history(path, history)

def write_flag_report(ctx, stage, vis=None):
    """Append a tagged flag snapshot of ``vis`` (default: the session MS) to
    the report history, replacing an earlier entry of the same stage."""
    path = ctx.path(FLAG_REPORT)
    summary = flag_summary(vis or ctx.ms)
    if not summary:
        raise RuntimeError(f'flagdata summary of {os.path.basename(vis or ctx.ms)} returned nothing')
    entry = {'stage': stage, **summary}
    history = [e for e in _read_flag_report(path) if e.get('stage') != stage]
    history.append(entry)
    _write_flag_history(path, history)

def probe_cal_flags(ctx, stage):
    """Report, as flag stage ``stage``, what the registered caltables would
    flag: apply them flag-only, write the report entry, then put the flags
    back as they were."""
    vis = ctx.ms

    # Checkpoint the flag-state, apply flags only, report, put it all back
    save_flags(vis, 'pre_probe')
    try:
        ctasks.applycal(vis=vis, applymode='flagonly',
                        flagbackup=False, **ctx.apply_args())
        write_flag_report(ctx, stage)
    finally:
        ctasks.flagmanager(vis=vis, mode='restore', versionname='pre_probe')
        ctasks.flagmanager(vis=vis, mode='delete', versionname='pre_probe')

def flag_fraction(vis):
    """Fraction of all data in ``vis`` that is flagged; -1 when flagdata
    returns no summary"""
    s = ctasks.flagdata(vis=vis, mode='summary')
    return float(s['flagged'] / s['total']) if s else -1.0
