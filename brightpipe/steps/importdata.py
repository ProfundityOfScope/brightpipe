"""
Import the idifits files into one raw MS, apply the online flags to it,
average it down, and keep only the averaged MS.

Order, and why:
  importfitsidi (all files, one MS) -> flag summary -> online flags from
  FLAG_CMD (onlineflags.apply, one flagdata pass, flagbackup=False) -> flag
  summary -> listobs -> split(width=chan_avg, timebin=time_avg) -> listobs ->
  delete the raw MS and any .flagversions beside it -> flagmanager save
  'Original' on the averaged MS -> schedule check -> flag report.

The online flags go on at 0.25 s because their edges come from the station
monitor data; applied after averaging they would round outward by up to a
bin. Nothing else is worth a pass over the raw MS: quack has no edge of its
own and tfcrop wants the averaged statistics. No flag version is ever saved
on the raw MS: its FLAG column alone is ~13 GB for a 100 GB file.
"""

REQUIRES = ('prepwork',)   # steps that must be complete before this one runs

import os
import shutil
from glob import glob
import casatools as ctools
import casatasks as ctasks

from .. import helpers
from .. import schedule
from .. import onlineflags
from .prepwork import IDI_DIR

# workdir-relative
MS_RAW = 'work/obs_raw.ms'
MS_AVG = 'work/obs.ms'
ONLINE_FLAG_LIST = 'work/support/online_flags.txt'


def run(ctx):
    cfg = ctx.config

    # Identify all idifits files
    idifits_paths = sorted(glob(os.path.join(ctx.path(IDI_DIR), '*.idifits')))
    if not idifits_paths:
        raise FileNotFoundError(f'no .idifits files in {ctx.path(IDI_DIR)}')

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
    helpers.write_flag_report(ctx, 'import_raw', vis=ms_raw)   # weight flags only

    # --- Online flags on the raw MS, one pass, no flag backup
    if cfg.apply_online_flags:
        stats = onlineflags.apply(ms_raw, ctx.path(ONLINE_FLAG_LIST),
                                  spw_map=cfg.online_flag_spw)
        print(f"[importdata] online flags: {stats['rows']} rows -> "
              f"{stats['commands']} commands in {stats['seconds']:.0f} s")
        stats['listfile'] = ONLINE_FLAG_LIST      # workdir-relative in state
        ctx.online_flags = stats
        helpers.write_flag_report(ctx, 'online_raw', vis=ms_raw)
    else:
        print('[importdata] online flags not applied (config.apply_online_flags)')

    _listobs(ctx, ms_raw, 'work/support/lobs_raw.txt')

    # --- Average down; from here on everything works on the small MS
    ctasks.split(
        vis=ms_raw,
        outputvis=ms_avg,
        datacolumn='data',
        width=cfg.chan_avg,
        timebin=cfg.time_avg
    )
    _listobs(ctx, ms_avg, 'work/support/lobs_avg.txt')

    # --- Ditch the big measurement set (and any flag versions beside it)
    _remove_ms(ms_raw)

    # --- First flag version lives on the averaged MS only
    ctasks.flagmanager(vis=ms_avg, mode='save', versionname='Original')

    # --- Every field with data must be one the schedule explains
    check_fields(ctx, ms_avg)

    # Update the context, then record the averaged flag state
    ctx.session_ms = MS_AVG
    ctx.save()
    helpers.write_flag_report(ctx, 'importdata')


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
    """Raise if the MS has a field with data that neither the schedule
    (ctx.fields) nor config.field_roles explains; warn when a field's phase
    center is more than ``max_sep_arcsec`` from the key-file position."""
    qa = ctools.quanta()
    with helpers.open_msmd(vis) as msmd:
        ids = sorted(set(msmd.fieldsforscans(msmd.scannumbers())))
        names = list(msmd.namesforfields(ids))
        centers = {}
        for i, n in zip(ids, names):
            pc = msmd.phasecenter(i)
            centers[n] = (qa.convert(pc['m0'], 'deg')['value'] % 360,
                          qa.convert(pc['m1'], 'deg')['value'])

    bad = schedule.unexplained_fields(ctx.fields, names, ctx.config.field_roles)
    if bad:
        raise RuntimeError(
            f'[importdata] fields with data that the schedule does not explain: '
            f'{bad}. Add them to config.field_roles (science/amp_cal/phase_cal) '
            f'or fix the key file, then rerun.')
    for n, (ra, dec) in centers.items():
        info = schedule.info_of(ctx.fields, n)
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
