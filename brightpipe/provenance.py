"""
What a session was made with: the software each completed step ran under
and the files in input/. Kept in state.json (``ran``, ``inputs``) and shown
in summary.md; the rollup says so when its sessions differ.
"""

import os
import hashlib
import platform
import subprocess
import importlib.metadata
from datetime import datetime, timezone

from . import __version__, layout

DIGEST_MAX_BYTES = 64 * 1024 ** 2   # a file up to this size gets a sha256; an idifits file is named by its size
CODE_STEPS = ('imaging', 'catalog', 'association')   # the steps whose rules decide what a rollup holds


def package_version(name):
    """Version of an installed package, None when it is not installed"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git(*args):
    """Output of a read-only git command run in the package folder; None
    when git is missing or the command fails"""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        done = subprocess.run(('git', '--no-optional-locks', '-C', here) + args,
                              capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return done.stdout.strip()


def software():
    """The versions a step runs under. ``commit`` is None when the package is
    not a git checkout. ``modified`` is True when a file of the package
    differs from the commit or is new, so the commit does not name the code."""
    commit = None
    modified = None
    if git('ls-files', '--error-unmatch', '__init__.py') is not None:    # this package is tracked here
        commit = git('rev-parse', '--short', 'HEAD')
    if commit is not None:
        modified = bool(git('status', '--porcelain', '--', '.'))
    return {'brightpipe': __version__, 'commit': commit, 'modified': modified,
            'casa': package_version('casatools'), 'pybdsf': package_version('bdsf'),
            'python': platform.python_version()}


def stamp():
    """The time now, UTC"""
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def code(record):
    """'brightpipe 0.3 (bcc46d7, modified)' from a record of software()"""
    if not record:
        return 'no record'
    text = f"brightpipe {record['brightpipe']}"
    if record.get('commit'):
        text += f" ({record['commit']}, modified)" if record.get('modified') else f" ({record['commit']})"
    return text


def describe(record):
    """One line for a record of software()"""
    if not record:
        return 'no record'
    parts = [code(record), f"CASA {record.get('casa') or 'unknown'}"]
    if record.get('pybdsf'):
        parts.append(f"PyBDSF {record['pybdsf']}")
    parts.append(f"Python {record.get('python') or 'unknown'}")
    return ', '.join(parts)


def inputs(ctx):
    """The files in input/ by name and size, the small ones with a sha256"""
    folder = ctx.path(layout.INPUT)
    found = []
    if not os.path.isdir(folder):
        return found
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.startswith('.') or not os.path.isfile(path):
            continue
        entry = {'name': name, 'bytes': os.path.getsize(path), 'sha256': None}
        if entry['bytes'] <= DIGEST_MAX_BYTES:
            with open(path, 'rb') as f:
                entry['sha256'] = hashlib.sha256(f.read()).hexdigest()
        found.append(entry)
    return found


def is_observing_log(name):
    """True for the observing log of a session, <exp>log.vlba: the pipeline
    reads nothing from it, so it can be put beside the key file at any time"""
    return name.lower().endswith('log.vlba')


def changed_inputs(recorded, now):
    """Names of the files that differ between two results of inputs(). An
    observing log that was added since is not a change; one that was
    recorded and then altered or removed is."""
    before = {entry['name']: entry for entry in recorded}
    after = {entry['name']: entry for entry in now}
    names = []
    for name in sorted(set(before) | set(after)):
        if name not in before and is_observing_log(name):
            continue
        if before.get(name) != after.get(name):
            names.append(name)
    return names


def step_codes(ctx):
    """What each of CODE_STEPS ran under, in one text, steps that follow each
    other under one code named together: 'brightpipe 0.3 (abc1234)', or
    'imaging: brightpipe 0.3 (abc1234); catalog, association: brightpipe
    0.3 (def5678)' for a session cataloged again under a later commit"""
    seen = []           # (code, [steps])
    for step in CODE_STEPS:
        text = code((ctx.ran or {}).get(step))
        if seen and seen[-1][0] == text:
            seen[-1][1].append(step)
        else:
            seen.append((text, [step]))
    if len(seen) == 1:
        return seen[0][0]
    return '; '.join(f"{', '.join(steps)}: {text}" for text, steps in seen)


def session_code(ctx):
    """What the steps behind a rollup ran under (step_codes); None when one
    of them has no record or ran on modified code, since then two sessions
    cannot be said to match. Two sessions match when each step of one ran
    under what the same step of the other ran under: a catalog made again
    under a later commit than the images sets no session apart from
    another that went the same way."""
    for step in CODE_STEPS:
        record = (ctx.ran or {}).get(step)
        if not record or record.get('modified') or not record.get('commit'):
            return None
    return step_codes(ctx)
