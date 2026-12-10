"""
Import the idifits files into one raw MS, apply the online flags to it,
average it down, and keep only the averaged MS.

Order, and why:
  importfitsidi (all files, one MS) -> drop PHASE_CAL -> flag summary ->
  schedule check on the raw MS (a field the schedule cannot explain stops
  the step here, before the slow part) -> online flags from FLAG_CMD
  (onlineflags.apply, one flagdata pass, flagbackup=False) -> flag summary
  -> listobs -> split(width=CHAN_AVG, timebin=TIME_AVG) -> listobs ->
  delete the raw MS and any .flagversions beside it -> flagmanager save
  'Original' on the averaged MS -> flag report.

The PHASE_CAL subtable (pulse-cal tones) goes first: nothing in CASA reads
it, split copies every subtable in full, and on BB435O it was 872 MB of a
1.3 GB MS, which every per-field split would have carried.

The online flags go on at 0.25 s because their edges come from the station
monitor data; applied after averaging they would round outward by up to a
bin. Nothing else is worth a pass over the raw MS: quack has no edge of its
own and tfcrop wants the averaged statistics. No flag version is ever saved
on the raw MS: its FLAG column alone is ~13 GB for a 100 GB file.
"""

REQUIRES = ('prepwork',)                                 # steps that must be complete first
FLAG_STAGES = ('import_raw', 'online_raw', 'importdata')   # flag-report stages this step writes

import os
import shutil
from glob import glob
import casatools as ctools
import casatasks as ctasks

from .. import flags, ms
from .. import layout
from .. import schedule
from .. import onlineflags

MS_RAW = layout.RAW_MS
MS_AVG = layout.SESSION_MS
ONLINE_FLAG_LIST = layout.report('online_flags.txt')

# 2 MHz channels and 2 s integrations put the 10%-smearing radius near 3",
# enough for the search box (imaging.BOX_ARCSEC); widening the box much
# beyond that means reducing these and importing again.
CHAN_AVG = 32             # 2048 -> 64 channels
TIME_AVG = '2s'           # 0.25 s -> 2 s
# Online-flag reasons that hit one subband only: synthesizer 1 drives the
# 8.4 GHz LO, the upper subband in this setup (sched .sum: 'VLBA Synth= 8.4 3.6 8.4').
ONLINE_FLAG_SPW = {'Syn 1 out of lock': layout.SUBBANDS['upper'],
                   'Syn 2 out of lock': layout.SUBBANDS['lower']}


def run(ctx):
    # Identify all idifits files
    idifits_paths = sorted(glob(ctx.path(layout.INPUT, '*.idifits')))
    if not idifits_paths:
        raise FileNotFoundError(f'no .idifits files in {ctx.path(layout.INPUT)}')

    ms_raw = ctx.path(MS_RAW)
    ms_avg = ctx.path(MS_AVG)

    # --- Import everything into one raw MS
    _remove_ms(ms_raw)
    _remove_ms(ms_avg)
    ctasks.importfitsidi(
        fitsidifile=idifits_paths,
        vis=ms_raw,
        constobsid=False,
        scanreindexgap_s=15.0
    )
    if ms.drop_subtable(ms_raw, 'PHASE_CAL'):
        print('[importdata] dropped the PHASE_CAL subtable (pulse-cal tones, unused)')
    flags.write_flag_report(ctx, 'import_raw', vis=ms_raw)   # weight flags only

    # --- Every field with data must be one the schedule explains
    check_fields(ctx, ms_raw)

    # --- Online flags on the raw MS, one pass, no flag backup
    stats = onlineflags.apply(ms_raw, ctx.path(ONLINE_FLAG_LIST), spw_map=ONLINE_FLAG_SPW)
    print(f"[importdata] online flags: {stats['rows']} rows -> "
          f"{stats['commands']} commands in {stats['seconds']:.0f} s")
    ctx.online_flags = {'rows': stats['rows'], 'commands': stats['commands']}
    flags.write_flag_report(ctx, 'online_raw', vis=ms_raw)

    _listobs(ctx, ms_raw, layout.report('lobs_raw.txt'))

    # --- Average down; from here on everything works on the small MS
    ctasks.split(
        vis=ms_raw,
        outputvis=ms_avg,
        datacolumn='data',
        width=CHAN_AVG,
        timebin=TIME_AVG
    )
    _listobs(ctx, ms_avg, layout.report('lobs_avg.txt'))

    # --- Ditch the big measurement set (and any flag versions beside it)
    _remove_ms(ms_raw)

    # --- First flag version lives on the averaged MS only
    flags.save_flags(ms_avg, 'Original')

    # Update the context, then record the averaged flag state
    ctx.session_ms = MS_AVG
    ctx.observation = _observation(ms_avg)
    ctx.save()
    flags.write_flag_report(ctx, 'importdata')


def _observation(vis):
    """UT start and end of an MS and the antennas that have data in it"""
    qa = ctools.quanta()
    with ms.open_table(vis) as tb:
        t = tb.getcol('TIME')
        with_data = set(tb.getcol('ANTENNA1').tolist()) | set(tb.getcol('ANTENNA2').tolist())
    with ms.open_msmd(vis) as msmd:
        names = list(msmd.antennanames())
    start = qa.time(qa.quantity(float(t.min()), 's'), form='ymd')[0]
    end = qa.time(qa.quantity(float(t.max()), 's'), form='ymd')[0]
    return {'start': start, 'end': end, 'start_s': float(t.min()),
            'antennas': [names[i] for i in sorted(with_data)]}


def _listobs(ctx, vis, rel_out):
    """listobs to a workdir-relative file, with the MS named relative to the
    workdir in the header instead of by its absolute path"""
    out = ctx.path(rel_out)
    ctasks.listobs(vis=vis, listfile=out, overwrite=True)
    with open(out, encoding='utf-8', errors='replace') as f:
        text = f.read()
    text = text.replace(ctx.workdir + os.sep, '').replace(ctx.workdir, '.')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(text)


def _remove_ms(path):
    """rmtables plus the .flagversions directory CASA keeps next to an MS"""
    if os.path.exists(path):
        ctasks.rmtables(path)
    fv = path + '.flagversions'
    if os.path.isdir(fv):
        shutil.rmtree(fv)


def check_fields(ctx, vis, max_sep_arcsec=1.0):
    """Raise if the MS has a field with data that neither the schedule nor
    config.field_roles explains; warn when a field's phase center is more
    than ``max_sep_arcsec`` from the key-file position."""
    with ms.open_msmd(vis) as msmd:
        ids = sorted(set(msmd.fieldsforscans(msmd.scannumbers())))
        names = list(msmd.namesforfields(ids))
        centers = {}
        for i, n in zip(ids, names):
            centers[n] = ms.phase_center_deg(msmd, i)

    fields = ctx.schedule()
    bad = schedule.unexplained_fields(fields, names, ctx.config.field_roles)
    if bad:
        raise RuntimeError(
            f'[importdata] fields with data that the schedule does not explain: '
            f'{bad}. Add them to config.field_roles (science/amp_cal/phase_cal) '
            f'or fix the key file, then rerun.')
    for n, (ra, dec) in centers.items():
        info = schedule.info_of(fields, n)
        if info is None or info['ra'] is None:
            continue   # explained by an override only, or no catalog position
        sep = schedule.separation_arcmin(ra, dec, info['ra'], info['dec']) * 60.0
        if sep > max_sep_arcsec:
            print(f'[importdata] warning: {n} phase center is {sep:.1f}" from '
                  f'the key-file position')
    roles = [ctx.role(n) for n in names]
    print(f'[importdata] {len(names)} fields with data: '
          f'{roles.count(schedule.SCIENCE)} science, '
          f'{roles.count(schedule.AMP_CAL)} amplitude cal, '
          f'{roles.count(schedule.PHASE_CAL)} phase cal')
