"""
Try to find the best calibrator to use for instrumental delays

This code loops over all the scans (excluding some at the start and end) and
does a fast fringefit for each potential choice of core antenna as reference,
which is all dumped out to search.sbd. That file is then examined to determine
the best refant/scan combo to use for SBD, using these metrics:
 - Number of antennas with solutions in any spw
 - Number of SNR>10 solutions out of (n_ant-1)*n_spw possible
 - Median SNR of solutions

Once a good setup is found, we record it and then do the SBD.
"""

REQUIRES = ('apriorical',)   # steps that must be complete before this one runs

import os
import numpy as np
import pandas as pd
import casatools as ctools
import casatasks as ctasks

from .. import helpers, plots
from ..context import CalTable

# workdir-relative
SEARCH_TB = 'work/calibration/search.sbd'
SBD_FILE = 'work/calibration/cal.sbd'
SEARCH_CSV = 'work/support/calibratorsearch.csv'
SEARCH_REPORT = 'work/support/calibratorsearch_report.txt'


def run(ctx):
    vis = ctx.ms
    cfg = ctx.config
    search_tb = ctx.path(SEARCH_TB)
    sbd_file = ctx.path(SBD_FILE)

    with helpers.open_msmd(vis) as msmd:
        ant_names = msmd.antennanames()
        ant_id = {name: i for i, name in enumerate(ant_names)}
        scan_field = {s: msmd.namesforfields(msmd.fieldsforscan(s))[0]
                      for s in msmd.scannumbers()}
        scan_ants = {s: set(msmd.antennasforscan(s)) for s in scan_field}

    # Calibrator scans in the interior
    scans = np.array(sorted(scan_field))
    lo, hi = scans.max() * 0.2, scans.max() * 0.8
    cal_scans = [s for s in scans
                 if lo < s < hi
                 and ctx.is_calibrator(scan_field[s])]

    ctasks.rmtables(search_tb)
    for ant in cfg.core_ants:
        if ant not in ant_id:
            print(f'[search] {ant} not in this MS, skipping')
            continue
        present = [s for s in cal_scans if ant_id[ant] in scan_ants[s]]
        for sb, spw in cfg.subbands.items():
            for scan in present:
                try:
                    ctasks.fringefit(
                        vis=vis,
                        caltable=search_tb,
                        spw=spw,
                        scan=str(scan),
                        solint='inf',
                        zerorates=True,
                        refant=ant,
                        minsnr=cfg.search_minsnr,
                        globalsolve=False,
                        append=os.path.exists(search_tb),
                        parang=True,
                        **ctx.apply_args(exclude=('sbd', 'gff'))  # rerun: not our own tables
                    )
                except RuntimeError as e:
                    print(f'[search] {ant}/{sb}/scan{scan}: {e}')
                    continue

    if not os.path.exists(search_tb):
        raise RuntimeError('[search] no fringefit solutions at all; '
                           'check the calibrator scans and config.core_ants')

    # Score the search table
    tb = ctools.table()
    tb.open(search_tb)
    try:
        df = pd.DataFrame({
            'spw': tb.getcol('SPECTRAL_WINDOW_ID'),
            'ant1': tb.getcol('ANTENNA1'),
            'refant': tb.getcol('ANTENNA2'),
            'scan': tb.getcol('SCAN_NUMBER'),
            'snr': tb.getcol('SNR')[0, 0]
        })
    finally:
        tb.close()

    df = df[df['ant1'] != df['refant']]
    df['viable'] = df['snr'] > cfg.search_minsnr
    df.to_csv(ctx.path(SEARCH_CSV))

    metrics = df.groupby(['scan', 'refant']).agg(
        n_antennas=('ant1', lambda x: x[df.loc[x.index, 'viable']].nunique()),
        n_viable=('viable', 'sum'),
        median_snr=('snr', 'median'),
        min_snr=('snr', 'min')
    ).sort_values(
        ['n_antennas', 'n_viable', 'median_snr'],
        ascending=False
    )  # type: ignore

    if metrics.empty:
        raise RuntimeError('[search] search table has no scorable solutions')

    with open(ctx.path(SEARCH_REPORT), 'w') as f:
        f.write(metrics.to_string() + '\n\n')
        for scan, refant in metrics.head(3).index:
            g = df[(df['scan'] == scan) & (df['refant'] == refant)]
            piv = g.pivot_table(
                values='snr',
                index='spw',
                columns='ant1',
                aggfunc='mean'
            )
            f.write(f'refant={ant_names[refant]} scan={scan}\n')
            f.write(piv.to_string() + '\n\n')

    # Record the winner
    best_scan, best_refant = metrics.index[0]
    ctx.refant = ant_names[best_refant]
    ctx.sbd_scan = str(best_scan)
    print(f'[search] refant={ctx.refant} scan={ctx.sbd_scan}')

    # solve sbd on that combo
    ctasks.rmtables(sbd_file)
    for spw in cfg.subbands.values():
        ctasks.fringefit(
            vis=vis,
            caltable=sbd_file,
            spw=spw,
            scan=ctx.sbd_scan,
            solint='inf',
            zerorates=True,
            refant=ctx.refant,
            minsnr=cfg.search_minsnr,
            append=os.path.exists(sbd_file),
            globalsolve=True,
            parang=True,
            **ctx.apply_args(exclude=('sbd', 'gff'))  # rerun: not our own tables
        )
    ctx.register(CalTable(SBD_FILE, 'nearest', [], 'sbd'))
    ctx.save()

    plots.make_all(ctx, which=['sbd'])
