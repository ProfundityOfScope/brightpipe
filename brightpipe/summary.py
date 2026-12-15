"""
summary.md at the top of a session directory: one page on the session,
rewritten after every step from state.json and the reports, so a
half-finished run has one too.
"""

import os
import json
import glob
import statistics

from . import layout, provenance, tables
from .classes import FOUND
from .config import ALL_STEPS

def write(ctx):
    sections = [header, inputs, flagging, calibration, splits, images, catalog, association, footer]
    lines = []
    for section in sections:
        lines.extend(section(ctx))
        lines.append('')
    with open(ctx.path('summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines).rstrip('\n') + '\n')


def _json(ctx, rel):
    path = ctx.path(rel)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def header(ctx):
    name = ctx.session_name
    steps = ALL_STEPS
    done = [s for s in steps if ctx.is_complete(s)]
    lines = [f'# {name}', '']
    obs = ctx.observation or {}
    if obs:
        lines.append(f"Observed {obs.get('start', '?')} to {obs.get('end', '?')} UT; "
                     f"antennas with data: {', '.join(obs.get('antennas', []))}.")
    lines.append(f'Steps complete: {len(done)} of {len(steps)}'
                 + (f' (up to {done[-1]})' if done else '') + '.')
    if ctx.field_subset:
        lines.append(f'**Field subset run**: only {", ".join(ctx.field_subset)} went through the last run; '
                     f'the steps that did them stay open until a run without --fields.')
    warning = ctx.config_warning()
    if warning:
        lines.append(f'**{warning}.**')
    return lines


def inputs(ctx):
    lines = ['## Inputs']
    idi = _json(ctx, layout.report('idi_tables.json')) or []
    for r in idi:
        nm = r.get('name') or {}
        src = f"SRC{nm['src']}" if nm else r['file']
        lines.append(f"- {r['file']}: {src}, {len(r.get('antennas', {}))} antennas, "
                     f"{len(r.get('sources', []))} sources")
    if ctx.inputs:
        total = 0
        digests = []
        for entry in ctx.inputs:
            total += entry['bytes']
            if entry['sha256']:
                digests.append(f"{entry['name']} sha256 {entry['sha256'][:12]}")
        line = f'- {layout.INPUT}/ as recorded: {len(ctx.inputs)} files, {total / 1e9:.2f} GB'
        if digests:
            line += '; ' + ', '.join(digests)
        lines.append(line)
    sched = _json(ctx, layout.SCHEDULE)
    if sched:
        roles = {}
        pointings = set()
        off_axis = 0
        for name, info in sched['fields'].items():
            roles[info['role']] = roles.get(info['role'], 0) + 1
            if info.get('pointing'):
                pointings.add(info['pointing'])
            if (info.get('pointing_offset_arcmin') or 0) > 3:
                off_axis += 1
        parts = [f'{n} {role}' for role, n in sorted(roles.items())]
        lines.append(f"- schedule {sched['key_file']}: {', '.join(parts)}; "
                     f"{len(pointings)} pointings, {off_axis} centers more than 3' off axis")
    if ctx.gains:
        lines.append(f"- gain curves from {ctx.gains['file']} (sha256 {ctx.gains['sha256']})")
    if ctx.online_flags:
        o = ctx.online_flags
        lines.append(f"- online flags: {o['rows']} FLAG_CMD rows -> {o['commands']} flagdata commands")
    manual = ctx.config.manual_flags
    if 'manual_flags' in ctx.pending_config():
        manual = ctx.applied['manual_flags']      # what the flagging step ran with, not what config.json says now
    if manual:
        lines.append('- manual flags:')
        for cmd in manual:
            lines.append(f'  - `{cmd}`')
    else:
        lines.append('- manual flags: none')
    return lines


def flagging(ctx):
    report = _json(ctx, layout.FLAG_REPORT) or []
    if not report:
        return ['## Flagging', 'no flag report yet']
    ants = sorted(report[-1].get('antenna', {}))
    lines = ['## Flagging', '', '| stage | total | ' + ' | '.join(ants) + ' |',
             '|---|---|' + '---|' * len(ants)]
    for e in report:
        cells = [f"{e.get('antenna', {}).get(a, float('nan')):.2f}" for a in ants]
        lines.append(f"| {e['stage']} | {e.get('total', float('nan')):.3f} | " + ' | '.join(cells) + ' |')
    if ctx.flag_suggestions:
        n = ctx.flag_suggestions['count']
        lines.append('')
        lines.append(f"Flag suggestions from Tsys and accor: {n} line(s) in {ctx.flag_suggestions['file']}"
                     + (' (copy what you agree with into manual_flags and rerun from flagging).' if n else '.'))
    return lines


def calibration(ctx):
    lines = ['## Calibration']
    if ctx.search:
        s = ctx.search
        how = 'from config' if s.get('overridden') else 'from the search'
        lines.append(f"- reference antenna {ctx.refant}, delay scan {ctx.sbd_scan} ({how})")
        for r in s.get('ranked', [])[:3]:
            lines.append(f"  - scan {r['scan']} refant {r['refant']}: {r['n_antennas']} antennas, "
                         f"{r['n_viable']} viable, median SNR {r['median_snr']:.0f}")
    if ctx.fringefit:
        ff = ctx.fringefit
        solved = ', '.join(f'{a} {f:.0%}' for a, f in ff['solved_fraction'].items())
        lines.append(f'- fringe-fit solutions kept per antenna: {solved}')
        for w in ff.get('weak_scans', []):
            lines.append(f"  - scan {w['scan']} ({w['field']}): {w['solved']:.0%} solved; "
                         f"science scans beside it: {', '.join(w['science_neighbors']) or 'none'}")
    if ctx.bandpass:
        b = ctx.bandpass
        lines.append(f"- bandpass on scans {b['scans']} ({', '.join(b['fields'])})"
                     + (f"; no solution for {', '.join(b['no_solution'])}" if b['no_solution'] else ''))
    if len(lines) == 1:
        lines.append('not yet')
    return lines


def _science(ctx):
    out = []
    for field, subbands in (ctx.sources or {}).items():
        for sb, e in subbands.items():
            if not e.get('is_cal'):
                out.append((field, sb, e))
    return out


def splits(ctx):
    sci = _science(ctx)
    if not sci:
        return ['## Splits', 'not yet']
    lines = ['## Splits']
    for sb in layout.SUBBANDS:
        rows = [e for f, s, e in sci if s == sb and e.get('flagged') is not None]
        if not rows:
            continue
        flagged = _median([e['flagged'] for e in rows])
        rms = _median([e.get('rms_natural') for e in rows])
        lost = [f for f, s, e in sci if s == sb and (e.get('flagged') or 0) > 0.5]
        lines.append(f"- {sb}: {len(rows)} science splits, median flagged {flagged:.0%}, "
                     f"predicted natural rms {rms * 1e6:.0f} uJy" if rms else
                     f"- {sb}: {len(rows)} science splits, median flagged {flagged:.0%}")
        if lost:
            lines.append(f"  - more than half flagged: {', '.join(lost)}")
    bright = [(f, s, e['snr_center']) for f, s, e in sci if (e.get('snr_center') or 0) > 5]
    if bright:
        lines.append('- coherent flux at the phase center above 5 sigma: '
                     + ', '.join(f'{f} {s} ({v:.0f})' for f, s, v in bright))
    return lines


def images(ctx):
    from .steps.imaging import CLEAN_SNR
    from .steps.catalog import DETECT_SNR as detect
    sci = [(f, s, e) for f, s, e in _science(ctx) if e.get('peak_snr') is not None or e.get('skipped')]
    if not sci:
        return ['## Images', 'not yet']
    imaged = [(f, s, e) for f, s, e in sci if not e.get('skipped')]
    skipped = [(f, s, e) for f, s, e in sci if e.get('skipped')]
    lines = ['## Images', f'- {len(imaged)} science splits imaged, {len(skipped)} skipped'
             + (': ' + ', '.join(f"{f} {s} ({e['skipped']})" for f, s, e in skipped) if skipped else '')]
    pos = [e['peak_snr'] for f, s, e in imaged]
    neg = [e['neg_peak_snr'] for f, s, e in imaged]
    lines.append(f"- peaks at or above {detect:.0f} sigma: {sum(v >= detect for v in pos)} positive, "
                 f"{sum(v >= detect for v in neg)} negative; between {CLEAN_SNR:.0f} and {detect:.0f}: "
                 f"{sum(CLEAN_SNR <= v < detect for v in pos)} positive, {sum(CLEAN_SNR <= v < detect for v in neg)} negative")
    for f, s, e in imaged:
        if e['peak_snr'] >= detect:
            lines.append(f"  - {f} {s}: {e['peak'] * 1e3:.2f} mJy at {e['peak_snr']:.1f} sigma, "
                         f"{e['offset_mas']:.0f} mas from the phase center"
                         + ('' if e.get('clean_ok', True) else ' (clean failed)'))
    ratios = [e['rms_ratio'] for f, s, e in imaged if e.get('rms_ratio')]
    if ratios:
        lines.append(f'- measured over predicted rms: median {_median(ratios):.2f}')
    cals = [e for field, subbands in ctx.sources.items() for e in subbands.values()
            if e.get('is_cal') and e.get('resid_rms')]
    if cals:
        dr = _median([e['flux_model'] / e['resid_rms'] for e in cals])
        lines.append(f'- calibrator images: {len(cals)}, median dynamic range {dr:.0f}')
    return lines


def catalog(ctx):
    path = ctx.path(layout.CATALOG, 'catalog_fields.ecsv')
    if not os.path.exists(path):
        return ['## Catalog', 'not yet']
    classes = {}
    detections = []
    for row in tables.read(path):
        classes[row['class']] = classes.get(row['class'], 0) + 1
        if row['class'] in FOUND:
            detections.append(row)
    lines = ['## Catalog', '- fields by class: '
             + ', '.join(f'{n} {c}' for c, n in sorted(classes.items()))]
    for row in detections:
        lines.append(f"  - {row['field']} ({row['class']}): lower {row['lower_snr'] or row['lower_detect_snr'] or '-'} sigma, "
                     f"upper {row['upper_snr'] or row['upper_detect_snr'] or '-'} sigma, offset {row['offset_mas'] or '-'} mas, "
                     f"alpha {row['alpha'] or '-'}")
    ceiling = ctx.noise_ceiling
    if ceiling:
        lines.append(f"- noise ceiling in use {ceiling['in_use']} sigma; this session measures {ceiling['snr']} "
                     f"({ceiling['field']} {ceiling['subband']}, deepest negative of {ceiling['images']} images "
                     f"of fields with nothing found)")
        if ceiling.get('joint'):
            joint = ceiling['joint']
            lines.append(f"- the joint images of the same fields measure {joint['snr']} "
                         f"({joint['field']}, {joint['images']} images)")
    return lines


def association(ctx):
    done = ctx.association
    if not done:
        return ['## Association', 'not yet']
    return ['## Association',
            f"- {done['scored']} detections and candidates scored against {done['fermi']} "
            f"(sha256 {done['sha256']}): {done['inside95']} inside the 95% ellipse of their Fermi source",
            f'- ratios in {layout.CATALOG}/associations.ecsv, the phase centers in {layout.CATALOG}/selection.ecsv']


def footer(ctx):
    lines = ['## Run']
    under = {}          # software line: the complete steps that ran under it
    for name, seconds in (ctx.durations or {}).items():
        line = f'- {name}: {seconds / 60:.1f} min'
        record = (ctx.ran or {}).get(name)
        if record and ctx.is_complete(name):
            line += f", finished {record['finished']}"
        if ctx.is_complete(name):
            text = provenance.describe(record) if record else 'software not recorded'
            if text not in under:
                under[text] = []
            under[text].append(name)
        lines.append(line)
    for text, names in under.items():
        lines.append(f"- {text}: {', '.join(names)}")
    plots = sorted(os.path.basename(p) for p in glob.glob(ctx.path(layout.PLOTS, '*.png')))
    if plots:
        lines.append(f"- plots in {layout.PLOTS}/: {', '.join(plots)}")
    return lines
