#!/usr/bin/env python3
"""
cloudphot -- was it cloudy? A diagnostic plot from a PhotStars Results CSV.

Four panels against UT:
  1. transparency: the comparison stars' combined flux relative to the clearest
     frames of the night (1 = as clear as the best frames)
  2. sky background (median of the sky in all the apertures' annuli)
  3. comparison-star scatter: how much the comparison stars disagree with each
     other (std of their relative fluxes, each normalised to the clear frames)
  4. the target's normalised relative flux
Frames with transparency below the threshold (default 90%) are shaded grey in
every panel. Clouds show up as transparency dropping while the sky gets
brighter, with the comparison stars disagreeing; twilight or the Moon raise the
sky without dimming the stars.

Terminal:
    cloudphot PB_7412_2026-11-29Results_g.csv
    cloudphot photstars_*/*Results_[gri].csv --threshold 0.85
    cloudphot Results_g.csv --out /some/folder/ --show

Python / notebook:
    from cloudphot import cloud_plot
    cloud_plot('PB_7412_2026-11-29Results_g.csv', show=True)

Fluxes are compared per second of exposure, so frames with different exposure
times are handled. The exposure times come from an 'exptime' column if the CSV
has one, otherwise from the EXPTIME header of each frame (the CSV's 'file'
column); if neither is available, equal exposures are assumed (and it says so).

Works with the Results_<filter>.csv files PhotStars writes (perform_phot /
perform_var_fwhm_phot); the plot is saved next to the CSV as
<name>_cloud_diagnostic.png unless --out says otherwise.
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

CLEAR_FRACTION = 0.2      # the clearest 20% of frames define "clear"
THRESHOLD = 0.9           # transparency below this is shaded as cloud


def _comp_numbers(df):
    """The comparison stars in the CSV (star_1, star_2, ...)."""
    nums = sorted({int(m.group(1)) for c in df.columns
                   for m in [re.match(r'star_(\d+)_flux$', c)] if m})
    if not nums:
        raise ValueError('no star_N_flux columns: is this a PhotStars Results CSV?')
    return nums


def _title_from_name(path):
    """'PB_7412_2026-11-29Results_g.csv' -> ('PB 7412', '2026-11-29', 'g')"""
    base = os.path.basename(path)
    m = re.match(r'(.*?)_?Results(?:_Cal)?_([^_.]+)\.csv$', base)
    if not m:
        return os.path.splitext(base)[0].replace('_', ' '), None, None
    stem, filt = m.group(1), m.group(2)
    d = re.match(r'(.*?)[_ ]?(\d{4}-\d{2}-\d{2})$', stem)
    star, date = (d.group(1), d.group(2)) if d else (stem, None)
    return star.replace('_', ' ').strip(), date, filt


def exposure_times(df, quiet=False):
    """Exposure time of each frame: the 'exptime' column if there is one, else
    EXPTIME from each frame's header. None if they can't all be found."""
    if 'exptime' in df:
        return pd.to_numeric(df['exptime'], errors='coerce')
    if 'file' not in df:
        if not quiet:
            print('  (no exposure times in the CSV: assuming equal exposures)')
        return None
    from astropy.io import fits
    times = []
    for f in df['file']:
        try:
            with fits.open(f) as hdul:
                h = next((h.header for h in hdul if 'EXPTIME' in h.header), None)
            times.append(float(h['EXPTIME']) if h is not None else np.nan)
        except Exception:
            times.append(np.nan)
    times = pd.Series(times, index=df.index)
    if times.isna().any():
        if not quiet:
            print(f'  (could not read EXPTIME for {int(times.isna().sum())} of {len(times)} frames: '
                  f'assuming equal exposures)')
        return None
    return times


def cloud_numbers(df, clear_fraction=CLEAR_FRACTION, exptime='auto'):
    """Transparency, sky and comparison-star scatter for each frame.
    Transparency uses flux per second; exptime: 'auto' (find it, see
    exposure_times), a sequence of times, or None (assume equal exposures)."""
    nums = _comp_numbers(df)
    flux = df[[f'star_{i}_flux' for i in nums]].sum(axis=1)
    if isinstance(exptime, str) and exptime == 'auto':
        exptime = exposure_times(df)
    if exptime is not None:
        exptime = pd.Series(np.asarray(exptime, dtype=float), index=df.index)
        if exptime.nunique() > 1:
            print(f'  exposure times vary ({exptime.min():g}-{exptime.max():g} s): '
                  f'comparing flux per second')
        flux = flux / exptime
    n_clear = max(3, int(round(clear_fraction * len(df))))
    clear = flux.nlargest(n_clear).index
    transparency = flux / flux.loc[clear].median()
    bkg = [c for c in df.columns if c.endswith('_background')]
    sky = df[bkg].median(axis=1) if bkg else pd.Series(np.nan, index=df.index)
    sky.attrs['per_second'] = False
    if exptime is not None and exptime.nunique() > 1:
        sky = sky / exptime            # sky per second too, so mixed exposures line up
        sky.attrs['per_second'] = True
    if all(f'star_{i}_relflux' in df for i in nums):
        rel = df[[f'star_{i}_relflux' for i in nums]]
    else:
        rel = df[[f'star_{i}_flux' for i in nums]].div(flux, axis=0)
    scatter = 100 * rel.div(rel.loc[clear].median()).std(axis=1)
    return transparency, sky, scatter


def cloud_plot(csv, out=None, threshold=THRESHOLD, show=False, clear_fraction=CLEAR_FRACTION,
               bands=None):
    """Make the four-panel cloud diagnostic for one PhotStars Results CSV.
    bands (optional): transparency levels to mark instead of the single threshold,
    as [(level, colour, label), ...] from lowest to highest, e.g.
    [(0.5, '0.65', 'dropped'), (0.8, '#f7c59f', '50-80%'), (0.9, '#fbe7a1', '80-90%')]:
    frames below the first level get the first colour, and so on.
    Returns the path of the saved PNG."""
    import matplotlib.pyplot as plt
    from astropy.time import Time

    df = pd.read_csv(csv)
    if 'Julian_Date' not in df:
        raise ValueError(f'{csv}: no Julian_Date column')
    df = df.sort_values('Julian_Date').reset_index(drop=True)
    transparency, sky, scatter = cloud_numbers(df, clear_fraction)

    jd = df['Julian_Date'].to_numpy()
    t0 = Time(np.floor(jd[0] - 0.5) + 0.5, format='jd')          # 0h UT of the first frame's date
    ut = (jd - t0.jd) * 24
    date = t0.datetime.date().isoformat()
    name, _, filt = _title_from_name(csv)
    tvals = transparency.to_numpy()
    if bands:
        levels = [b[0] for b in bands]
        shade = []
        for t in tvals:
            col = None
            for lev, colour, _ in bands:
                if t < lev:
                    col = colour
                    break
            shade.append(col)
        cloudy = np.array([c is not None for c in shade])
    else:
        levels = [threshold]
        cloudy = (transparency < threshold).to_numpy()
        shade = ['0.85' if c else None for c in cloudy]
    half = 0.5 * np.median(np.diff(ut)) if len(ut) > 1 else 0.01

    target = 'norm_target_rel_flux' if 'norm_target_rel_flux' in df else None
    n = 4 if target else 3
    fig, ax = plt.subplots(n, 1, figsize=(8, 2.25 * n), sharex=True)
    for a in ax:
        for x0, c in zip(ut, shade):
            if c is not None:
                a.axvspan(x0 - half, x0 + half, color=c, lw=0)
    ax[0].plot(ut, transparency, 'o-', ms=3, color='k')
    for lev in levels:
        ax[0].axhline(lev, ls=':', c='r')
    ax[0].set_ylabel('Comparison-star\nflux (transparency)')
    ax[1].plot(ut, sky, 'o-', ms=3, color='tab:blue')
    ax[1].set_ylabel('Sky background\n(ADU/s)' if sky.attrs.get('per_second') else 'Sky background\n(ADU)')
    ax[2].plot(ut, scatter, 'o-', ms=3, color='tab:orange')
    ax[2].set_ylabel('Comparison-star\nscatter (%)')
    if target:
        err = df['norm_target_rel_flux_error'] if 'norm_target_rel_flux_error' in df else None
        ax[3].errorbar(ut, df[target], err, fmt='o-', ms=3, color='green')
        ax[3].set_ylabel(f'{name}\nrelative flux')
    ax[-1].set_xlabel(f'UT (hours), {date}')
    label = f'{name}, {date}' + (f', {filt}' if filt else '')
    if bands:
        parts, lo = [], None
        for lev, colour, name_ in bands:
            k = int(np.sum((tvals < lev) & (tvals >= lo if lo is not None else True)))
            parts.append(f'{name_}: {k}')
            lo = lev
        from matplotlib.patches import Patch
        ax[0].legend(handles=[Patch(color=c, label=f'{n_} (< {l:.0%})' if i == 0 else n_)
                              for i, (l, c, n_) in enumerate(bands)],
                     fontsize=7, loc='lower left', framealpha=0.9)
        ax[0].set_title(f'{label}\n' + ', '.join(parts) + f' (of {len(df)} frames)', fontsize=10)
    else:
        ax[0].set_title(f'{label}: grey = transparency below {threshold:.0%} (cloud)  '
                        f'[{cloudy.sum()} of {len(df)} frames]', fontsize=10)
    plt.tight_layout()

    stem = os.path.splitext(os.path.basename(csv))[0]
    folder = os.path.expanduser(out) if out else os.path.dirname(os.path.abspath(csv))
    os.makedirs(folder, exist_ok=True)
    png = os.path.join(folder, f'{stem}_cloud_diagnostic.png')
    plt.savefig(png, dpi=110)
    if show:
        plt.show()
    else:
        plt.close(fig)

    corr = np.corrcoef(transparency, sky)[0, 1] if sky.notna().all() else np.nan
    print(f'{os.path.basename(csv)}: {cloudy.sum()} of {len(df)} frames below {max(levels):.0%} '
          f'transparency (lowest {transparency.min():.0%}); sky vs transparency r = {corr:+.2f}')
    print(f'  -> {png}')
    return png


def main(argv=None):
    p = argparse.ArgumentParser(description='Cloud diagnostic plot from PhotStars Results CSVs.')
    p.add_argument('csv', nargs='+', help='PhotStars Results CSV file(s)')
    p.add_argument('--threshold', type=float, default=THRESHOLD,
                   help=f'transparency below this is shaded as cloud (default {THRESHOLD})')
    p.add_argument('--out', help='folder for the plots (default: next to each CSV)')
    p.add_argument('--show', action='store_true', help='also open the plot in a window')
    a = p.parse_args(argv)
    if not a.show:
        import matplotlib
        matplotlib.use('Agg')
    status = 0
    for f in a.csv:
        try:
            cloud_plot(f, out=a.out, threshold=a.threshold, show=a.show)
        except Exception as e:
            print(f'{f}: {e}')
            status = 1
    return status


if __name__ == '__main__':
    sys.exit(main())
