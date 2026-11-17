"""
Field roles from the sched keyin file.

The correlator writes one MS field per phase center plus one per calibrator,
so the names in the FIELD table do not say what anything is. The sched key
file with the multi-phase-center additions (``<exp>_mpc.key``) does: every
scan line is labelled ``object: amplitude calibrator | primary target |
primary target phase calibrator prior/after | secondary target`` and carries
``centers='<pointing>_pcn'`` or ``centers=''``; a ``pcenters`` block maps each
pointing to its ``P<field>p<center>`` phase centers; source lines carry
``// CAL``, ``// TAG`` or the VLASS component name ``// V1Q J...``.

Rules applied here:

* phase centers of a target pointing are science fields;
* a target pointing with no phase centers is a science field under its own
  name (the correlator used the pointing position);
* anything scanned as a calibrator is a calibrator, amplitude or phase;
* a pointing that has phase centers is not itself a field.

Nothing here needs CASA. ``python -m brightpipe.schedule <key>`` prints the
table.
"""

from __future__ import annotations

import os
import re
import sys
import json
import math
from glob import glob

SCIENCE = 'science'
AMP_CAL = 'amp_cal'
PHASE_CAL = 'phase_cal'
CAL_ROLES = (AMP_CAL, PHASE_CAL)
ROLES = (SCIENCE, AMP_CAL, PHASE_CAL)

_TARGET = 'target'          # internal, before expansion into fields

_CATALOG_RE = re.compile(
    r"^\s*source\s*=\s*'([^']*)'\s+RA\s*=\s*(\S+)\s+DEC\s*=\s*(\S+)", re.I)
_COMMENT_RE = re.compile(r"//\s*(.*?)\s*$")
_PCN_RE = re.compile(r"^\s*name\s*=\s*'([^']+?)_pcn'\s+sources\s*=\s*(.*?)\s*/\s*$", re.I)
_SCAN_SRC_RE = re.compile(r"^\s*source\s*=\s*'?\s*([^\s'/]+)", re.I)
_DWELL_RE = re.compile(r"dwell\s*=\s*([\d.]+)", re.I)
_CENTERS_RE = re.compile(r"centers\s*=\s*'([^']*)'", re.I)
_LABEL_RE = re.compile(r"object:\s*(.*?)\s*$", re.I)
_EXPCODE_RE = re.compile(r"^\s*expcode\s*=\s*'([^']+)'", re.I)


def normalize(name):
    """Field name as compared across key file and MS: stripped, upper-case.
    The correlator upper-cases ``P221p02`` and one key has ``'NRAO530 '``."""
    return str(name).strip().upper()


def hms_to_deg(text):
    sign = -1.0 if text.strip().startswith('-') else 1.0
    h, m, s = (float(x) for x in text.strip().lstrip('+-').split(':'))
    return sign * 15.0 * (h + m / 60.0 + s / 3600.0)


def dms_to_deg(text):
    sign = -1.0 if text.strip().startswith('-') else 1.0
    d, m, s = (float(x) for x in text.strip().lstrip('+-').split(':'))
    return sign * (d + m / 60.0 + s / 3600.0)


def separation_arcmin(ra1, dec1, ra2, dec2):
    """Great-circle separation of two (ra, dec) in degrees, in arcmin"""
    r1, d1, r2, d2 = (math.radians(x) for x in (ra1, dec1, ra2, dec2))
    a = (math.sin((d2 - d1) / 2) ** 2
         + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2)
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a)))) * 60.0


def pb_gain(offset_arcmin, freq_hz, diameter_m=25.0, fwhm_scale=1.22):
    """Gaussian primary-beam power at ``offset_arcmin`` from the pointing
    center, FWHM = fwhm_scale * lambda / D (about 11' at 4.4 GHz and 6.4' at
    7.8 GHz for the VLBA). Approximate; for the catalog, not for correcting."""
    fwhm_arcmin = math.degrees(fwhm_scale * (299792458.0 / freq_hz) / diameter_m) * 60.0
    return math.exp(-4.0 * math.log(2.0) * (offset_arcmin / fwhm_arcmin) ** 2)


# ----------------------------------------------------------------------
# parsing
def parse_key(path):
    """Raw content of a key file: experiment code, source catalog, pcenters
    block and scan list. See ``fields_from_key`` for the interpreted table."""
    sources = {}      # name -> {'ra', 'dec', 'comment'}
    pcenters = {}     # pointing -> [center names]
    scans = []        # {'source', 'dwell', 'centers', 'label', 'line'}
    experiment = None
    in_pcenters = False

    with open(path, encoding='utf-8', errors='replace') as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip('\n')
            stripped = line.strip()
            if not stripped or stripped.startswith('!'):
                continue

            m = _EXPCODE_RE.match(line)
            if m and experiment is None:
                experiment = m.group(1).strip()
                continue

            low = stripped.lower()
            if low.startswith('pcenters'):
                in_pcenters = True
                continue
            if low.startswith('endcent'):
                in_pcenters = False
                continue
            if in_pcenters:
                m = _PCN_RE.match(line)
                if m:
                    pcenters[m.group(1).strip()] = re.findall(r"'([^']+)'", m.group(2))
                continue

            m = _CATALOG_RE.match(line)
            if m:
                cm = _COMMENT_RE.search(line)
                sources[m.group(1).strip()] = {
                    'ra': hms_to_deg(m.group(2)),
                    'dec': dms_to_deg(m.group(3)),
                    'comment': cm.group(1).strip() if cm else '',
                }
                continue

            if 'dwell' in low and _SCAN_SRC_RE.match(line):
                dm = _DWELL_RE.search(line)
                cm = _CENTERS_RE.search(line)
                lm = _LABEL_RE.search(line)
                scans.append({
                    'source': _SCAN_SRC_RE.match(line).group(1).strip(),
                    'dwell': float(dm.group(1)) if dm else None,
                    'centers': cm.group(1).strip() if cm else None,
                    'label': lm.group(1).strip() if lm else '',
                    'line': lineno,
                })

    return {'key_file': os.path.basename(path), 'experiment': experiment,
            'sources': sources, 'pcenters': pcenters, 'scans': scans}


def _role_from_labels(labels, comment):
    low = [l.lower() for l in labels if l]
    if any('calibrator' in l and 'amplitude' in l for l in low):
        return AMP_CAL
    if any('calibrator' in l for l in low):
        return PHASE_CAL
    if any('target' in l for l in low):
        return _TARGET
    c = (comment or '').strip().upper()
    if c == 'CAL':
        return PHASE_CAL
    if c == 'TAG':
        return _TARGET
    return None


def fields_from_key(path, dup_arcsec=1.0, strict=False):
    """Interpret a key file into ``{field_name: info}`` for every field the
    correlator produced, in key-file order. ``info`` has ``name``, ``role``,
    ``pointing``, ``ra``, ``dec`` (deg), ``vlass`` (VLASS component name or
    None), ``pointing_offset_arcmin``, ``duplicate_of`` (name of an earlier
    center of the same pointing within ``dup_arcsec``, else None), ``n_scans``
    and ``dwell_s`` (total scheduled seconds on the pointing).

    A scanned source or listed center that is missing from the key's own
    source catalog (seen in a BB435 template key) still becomes a field, with
    ``ra``/``dec`` None and a ``note``; ``strict=True`` raises instead."""
    key = parse_key(path)
    sources, pcenters = key['sources'], key['pcenters']
    if not key['scans']:
        raise ValueError(f'{path}: no scan lines found (is this a sched key file?)')
    nowhere = {'ra': None, 'dec': None, 'comment': ''}

    # one entry per scanned source: labels seen, centers group, time
    scanned = {}
    for sc in key['scans']:
        e = scanned.setdefault(sc['source'], {'labels': [], 'centers': set(), 'n': 0, 'dwell': 0.0})
        e['labels'].append(sc['label'])
        if sc['centers']:
            e['centers'].add(sc['centers'][:-4] if sc['centers'].lower().endswith('_pcn') else sc['centers'])
        e['n'] += 1
        e['dwell'] += sc['dwell'] or 0.0

    unresolved, missing = [], []
    fields = {}

    def add(name, role, pointing, ra, dec, vlass, offset, n, dwell):
        fields[name] = {
            'name': name, 'role': role, 'pointing': pointing,
            'ra': ra, 'dec': dec, 'vlass': vlass,
            'pointing_offset_arcmin': round(offset, 3) if offset is not None else None,
            'duplicate_of': None, 'n_scans': n, 'dwell_s': dwell,
        }
        if ra is None:
            fields[name]['note'] = 'not in the key file source catalog'

    def offset_of(a, b):
        if None in (a['ra'], a['dec'], b['ra'], b['dec']):
            return None
        return separation_arcmin(a['ra'], a['dec'], b['ra'], b['dec'])

    for src, e in scanned.items():
        cat = sources.get(src)
        if cat is None:
            missing.append(src)
            cat = nowhere
        role = _role_from_labels(e['labels'], cat['comment'])
        if role is None:
            unresolved.append(src)
            continue
        if role != _TARGET:
            add(src, role, src, cat['ra'], cat['dec'], None, 0.0, e['n'], e['dwell'])
            continue
        groups = e['centers'] or {src}
        centers = [c for g in groups for c in pcenters.get(g, [])]
        if not centers:
            # target pointing with no phase centers: correlated at the pointing
            add(src, SCIENCE, src, cat['ra'], cat['dec'], None, 0.0, e['n'], e['dwell'])
            continue
        prev = []
        for c in centers:
            cc = sources.get(c)
            if cc is None:
                missing.append(c)
                cc = nowhere
            comment = cc['comment']
            vlass = comment if comment and comment.upper() not in ('CAL', 'TAG') else None
            add(c, SCIENCE, src, cc['ra'], cc['dec'], vlass, offset_of(cat, cc),
                e['n'], e['dwell'])
            for p in prev:
                sep = offset_of(fields[p], cc)
                if sep is not None and sep * 60.0 < dup_arcsec:
                    fields[c]['duplicate_of'] = p
                    break
            prev.append(c)

    if missing and strict:
        raise ValueError(f'{path}: scanned or listed sources missing from the '
                         f'source catalog: {sorted(set(missing))}')
    if unresolved:
        raise ValueError(f'{path}: cannot tell target from calibrator for '
                         f'{sorted(unresolved)} (no object: label, no // CAL or // TAG)')
    return fields


# ----------------------------------------------------------------------
# lookups shared with the pipeline
def role_of(fields, name, overrides=None):
    """Role of an MS field name, or None if the schedule does not know it.
    ``overrides`` ({name: role}) from config wins; names compare normalized."""
    key = normalize(name)
    for k, v in (overrides or {}).items():
        if normalize(k) == key:
            if v not in ROLES:
                raise ValueError(f'field_roles[{k!r}] = {v!r}; must be one of {ROLES}')
            return v
    for k, info in fields.items():
        if normalize(k) == key:
            return info['role']
    return None


def info_of(fields, name):
    key = normalize(name)
    for k, info in fields.items():
        if normalize(k) == key:
            return info
    return None


def unexplained_fields(fields, ms_names, overrides=None):
    """MS field names that neither the schedule nor the overrides explain"""
    return [n for n in ms_names if role_of(fields, n, overrides) is None]


def unexplained_sources(fields, names, overrides=None):
    """Like unexplained_fields, but a pointing name counts as explained: the
    correlator's SOURCE table lists each pointing beside its phase centres."""
    pointings = set()
    for info in fields.values():
        if info.get('pointing'):
            pointings.add(normalize(info['pointing']))
    out = []
    for name in unexplained_fields(fields, names, overrides):
        if normalize(name) not in pointings:
            out.append(name)
    return out


def find_key(*dirs):
    """The one ``*_mpc.key`` in the given directories. A plain ``*.key``
    without the ``_mpc`` suffix has no phase centers and is refused."""
    mpc, plain = [], []
    for d in dirs:
        if d and os.path.isdir(d):
            for p in sorted(glob(os.path.join(d, '*.key'))):
                (mpc if p.lower().endswith('_mpc.key') else plain).append(p)
    if len(mpc) == 1:
        return mpc[0]
    if len(mpc) > 1:
        raise RuntimeError(f'more than one *_mpc.key found: {mpc}')
    if plain:
        raise FileNotFoundError(
            f'only {[os.path.basename(p) for p in plain]} found; the pipeline needs '
            f'the multi-phase-center version (<exp>_mpc.key, from the VOBS '
            f'directory of the session) because the plain key has no phase centers')
    raise FileNotFoundError(
        f'no <exp>_mpc.key in {[d for d in dirs if d]}; fetch it from '
        f'https://www.vlba.nrao.edu/astro/VOBS/astronomy/<mon><yy>/<exp>/ and '
        f'put it next to the .idifits files')


def summary(fields):
    """Few-line human summary"""
    by_role = {r: [n for n, f in fields.items() if f['role'] == r] for r in ROLES}
    centerless = [n for n, f in fields.items() if f['role'] == SCIENCE and f['pointing'] == n]
    dups = [(n, f['duplicate_of']) for n, f in fields.items() if f['duplicate_of']]
    pointings = sorted({f['pointing'] for f in fields.values() if f['role'] == SCIENCE})
    lines = [f'{len(fields)} fields: {len(by_role[SCIENCE])} science in {len(pointings)} '
             f'pointings, {len(by_role[AMP_CAL])} amplitude calibrators, '
             f'{len(by_role[PHASE_CAL])} phase calibrators']
    if centerless:
        lines.append(f'  science fields under their pointing name (no phase centers): '
                     f'{", ".join(centerless)}')
    if dups:
        lines.append('  duplicate phase centers (not imaged): '
                     + ', '.join(f'{a} = {b}' for a, b in dups))
    far = [(n, f['pointing_offset_arcmin']) for n, f in fields.items()
           if (f['pointing_offset_arcmin'] or 0.0) > 3.0]
    if far:
        lines.append('  centers more than 3\' off their pointing: '
                     + ', '.join(f"{n} ({o:.1f}')" for n, o in far))
    noted = [n for n, f in fields.items() if f.get('note')]
    if noted:
        lines.append(f'  not in the key file source catalog (no position): {", ".join(noted)}')
    return '\n'.join(lines)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = '--json' in args
    paths = [a for a in args if a != '--json']
    if not paths:
        print(__doc__)
        return 1
    for p in paths:
        fields = fields_from_key(p)
        if as_json:
            print(json.dumps(fields, indent=2))
        else:
            print(os.path.basename(p))
            print(summary(fields))
            print(f'{"field":10} {"role":9} {"pointing":9} {"offset\'":>7}  vlass')
            for n, f in fields.items():
                off = f['pointing_offset_arcmin']
                print(f'{n:10} {f["role"]:9} {f["pointing"]:9} {off if off is None else f"{off:7.2f}":>7}  {f["vlass"] or ""}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
