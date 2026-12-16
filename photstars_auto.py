"""
photstars_auto -- PhotStars with everything worked out from the images.

Give a folder and a star (and optionally the filters); it finds the star's
images in the folder (and its subfolders), works out the night(s) and filters
from the headers, picks the sharpest frame as the reference image, finds the
comparison stars, writes the config, saves a check plot of the reference image,
and runs the same photometry as photstars26 (perform_var_fwhm_phot,
calc_ap_ratio, find_mags, light curves).

From a notebook:
    from photstars_auto import run_photstars
    run_photstars('/path/to/folder', 'SDSS J085336.03+072033.5')
    run_photstars('/path/to/folder', 'PT Per', filters=['g', 'r'], period=0.1, phase_zero=2461000.5)
    run_photstars('/path/to/folder', 'J0853', simbad='SDSS J085336.03+072033.5')   # files use a short name

From a terminal (see the `photstars` command next to this file):
    photstars /path/to/folder "SDSS J085336.03+072033.5"
    photstars /path/to/folder "J0853" --simbad "SDSS J085336.03+072033.5"   (files use a short name)
    photstars . "PT Per" --filters g,r --date 2026-12-12

Changing the comparison stars: the check plot numbers the top candidates (in
use: green; others: yellow). Look with --check (stops after the plot), then
rerun with --exclude 2,4 (drop those, next best fill in) or --use 0,1,3,5,7
(exactly those). Numbers belong to one night's reference image, so with several
nights give --date too. In a notebook: use=[...], exclude=[...], check_only=True.

Clouds: transparency = the comparison stars' combined flux per second relative to
the clearest 20% of frames, as in cloudphot. By default frames below 50% are
dropped, and frames at 50-80% and 80-90% are kept but labelled: in the printed
summary, in a 'cloud' column of the Results CSV, and shaded in the cloud plot,
<title>_cloud_<filter>.png (its bottom panel is the target's light curve).
--trans 80 / --trans 90 drops everything below that instead; --trans 0 keeps
every frame; --plainsum (the old behaviour) also keeps every frame. Dropped frames
are measured once, then the photometry is redone without them, so nothing
downstream sees them. Each filter also gets <title>_transparency_<filter>.csv
(every frame, its transparency, label and whether it was used).

Results go to <folder>/photstars_<star>_<date>/ : the config file, the CSVs,
the reference-image check plot and the light-curve plots.
"""
import os
import re
import glob
import datetime
import warnings

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats

warnings.filterwarnings('ignore')

# ---- Default settings (the same as photstars26.ipynb) ----
RDNOISE = 1.7
GAIN = 1.76            # None = 4*EGAIN from each header
AP_FWHM = 1.25         # aperture radius = AP_FWHM x FWHM of each frame ...
AP_MIN = 4             # ... but at least AP_MIN px
AP_R = 8               # fixed aperture (px), used if a frame's FWHM can't be measured
AN_I = 15              # sky annulus at least AN_I-AN_O px (inner edge also at least 3 x FWHM)
AN_O = 25
LARGE_FWHM = 4         # calc_ap_ratio larger aperture = LARGE_FWHM x FWHM (at least 3)
# comparison-star finding (createconfig.find_comparison_stars)
N_STARS = 5            # comparison stars to use (default; n_comp / --ncomp)
COMBINE = 'robust'     # comparison stars: 'robust' (plain sum that drops/clips misbehaving stars) or 'sum' (--plainsum)
COMP_RMS_CUT = 3.0     # drop a comparison star that is this many times noisier than the others
COMP_FRAME_CLIP = 5.0  # leave a star out of a frame where it is this many sigma off
TRANS_FLOOR = 0.5      # default: drop frames below this transparency (not with --plainsum)
TRANS_LABELS = (0.8, 0.9)  # default: label (keep) frames below these transparencies
EDGE_BUFFER = 100
SAT_LIMIT = 35000
SAT_TRIGGER = 60000    # the photometry drops a frame if a pixel in a star's aperture is above this
SAT_CHECK_RADIUS = 25  # px around each comparison candidate checked against SAT_TRIGGER on every frame
COMP_AP_R = 8
MIN_SEP_TARGET = 30
N_CANDIDATES = 15      # comparison-star candidates shown (numbered) in the check plot
# reference image: sharpest of up to this many frames spread through the night
REF_SAMPLE = 12

IMAGE_ENDINGS = ('.fts.fz', '.fits.fz', '.fit.fz', '.fts', '.fits', '.fit')


# ------------------------------------------------------------------ helpers

def _header(path):
    """The image header (extension 1 for .fz files, else the primary)."""
    with fits.open(path) as hdul:
        for h in hdul:
            if h.header.get('NAXIS', 0) >= 2 or h.header.get('ZNAXIS', 0) >= 2:
                return h.header.copy()
        return hdul[0].header.copy()


def _start_time(hdr):
    """Exposure start (pyscope: UT = start; DATE-OBS = end of readout)."""
    exptime = float(hdr.get('EXPTIME', 0))
    if 'UT' in hdr:
        return Time(hdr['UT'], scale='utc')
    return Time(hdr['DATE-OBS'], scale='utc') - (exptime + 1.1) / 86400.0


def _name_key(star):
    """The name with case and separators (spaces, _, -, +, .) ignored: 'PB 7412',
    'PB_7412', 'pb7412' and 'PB-7412' all give 'pb7412'."""
    return re.sub(r'[\s_\-+.]+', '', str(star).strip()).lower()


def find_star_images(folder, star):
    """FITS files in folder (and subfolders) whose name contains the star's name,
    ignoring case and separators (spaces, _, -, +, .). If none do, files whose
    OBJECT or BLKNAME header is the star."""
    files = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith('.') and not d.startswith('photstars_')]
        files += [os.path.join(root, n) for n in names if n.lower().endswith(IMAGE_ENDINGS)]
    key = _name_key(star)
    found = [f for f in files if key and key in _name_key(os.path.basename(f))]
    if not found:
        for f in files:
            try:
                h = _header(f)
            except Exception:
                continue
            if any(_name_key(str(h.get(k, ''))) == key for k in ('OBJECT', 'BLKNAME')):
                found.append(f)
    return sorted(found)


def describe_images(paths):
    """Filter, start time and night of each image. The night is the UT date of
    the first frame of a run of frames with no gap longer than 8 hours."""
    info = []
    for p in paths:
        try:
            h = _header(p)
            info.append({'path': p, 'filter': str(h.get('FILTER', '')).strip(),
                         'time': _start_time(h), 'fwhm': h.get('FWHM')})
        except Exception as e:
            print(f'  skipping {os.path.basename(p)}: {e}')
    info.sort(key=lambda d: d['time'].jd)
    night = None
    for k, d in enumerate(info):
        if k == 0 or (d['time'].jd - info[k - 1]['time'].jd) > 8 / 24:
            night = d['time'].datetime.date().isoformat()
        d['night'] = night
    return info


def measure_fwhm(path, pipe):
    """Median FWHM (px) of up to 30 bright, unsaturated, isolated stars."""
    from photutils.detection import find_peaks
    data = pipe._get_data(path)
    _, med, std = sigma_clipped_stats(np.asarray(data)[::4, ::4], sigma=5.0)
    peaks = find_peaks(np.asarray(data), threshold=med + 20 * std, box_size=11, border_width=50)
    if peaks is None or len(peaks) == 0:
        return np.nan
    peaks = peaks[peaks['peak_value'] < SAT_LIMIT]
    peaks.sort('peak_value', reverse=True)
    pos = list(zip(peaks['x_peak'][:30], peaks['y_peak'][:30]))
    fw = pipe.find_fwhm(path, positions=pos, size=30, data=data)
    return float(np.median(fw)) if len(fw) else np.nan


def pick_reference(frames, pipe, star_ra, star_dec):
    """Sharpest frame (smallest FWHM) among up to REF_SAMPLE frames spread
    through the night that have a WCS with the star on the image."""
    idx = np.unique(np.linspace(0, len(frames) - 1, min(REF_SAMPLE, len(frames))).round().astype(int))
    best, best_fwhm = None, np.inf
    for k in idx:
        f = frames[k]
        try:
            h = _header(f['path'])
            w = WCS(h)
            x, y = w.all_world2pix(star_ra, star_dec, 0)
            ny, nx = int(h.get('NAXIS2') or h.get('ZNAXIS2')), int(h.get('NAXIS1') or h.get('ZNAXIS1'))
            if not (w.has_celestial and EDGE_BUFFER < x < nx - EDGE_BUFFER and EDGE_BUFFER < y < ny - EDGE_BUFFER):
                continue
        except Exception:
            continue
        fwhm = f['fwhm'] if f['fwhm'] not in (None, '') else measure_fwhm(f['path'], pipe)
        try:
            fwhm = float(fwhm)
        except Exception:
            continue
        print(f"    {os.path.basename(f['path'])}: FWHM {fwhm:.2f} px")
        if np.isfinite(fwhm) and fwhm < best_fwhm:
            best, best_fwhm = f['path'], fwhm
    return best, best_fwhm


class _Plots:
    """Save the figures the PhotStars functions make, and show them only when
    running in a notebook (in a terminal they are just saved)."""

    def __init__(self, show):
        import matplotlib.pyplot as plt
        self.plt, self.show_figs = plt, show
        self.real_show = plt.show

    def capture(self, save_as=None):
        plots = self

        class _Ctx:
            def __enter__(self_):
                def _show(*a, **k):
                    if save_as:
                        plots.plt.savefig(save_as, dpi=120, bbox_inches='tight')
                        print(f'  saved {save_as}')
                    if plots.show_figs:
                        plots.real_show(*a, **k)
                    else:
                        plots.plt.close('all')
                plots.plt.show = _show

            def __exit__(self_, *exc):
                plots.plt.show = plots.real_show
                if not plots.show_figs:
                    plots.plt.close('all')
        return _Ctx()


def plot_check(ref, star, target_ra, target_dec, candidates, used, vsx_table, title):
    """Reference image with the target (red), the numbered comparison-star
    candidates (in use: green; others: yellow) and known variables (magenta)."""
    import matplotlib.pyplot as plt
    from astropy.visualization import ZScaleInterval, ImageNormalize
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    with fits.open(ref) as hdul:
        hdu = next(h for h in hdul if h.data is not None and getattr(h.data, 'ndim', 0) == 2)
        data, w = hdu.data, WCS(hdu.header)
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(data, origin='lower', cmap='gray', norm=ImageNormalize(data, interval=ZScaleInterval()))
    x, y = w.all_world2pix(target_ra, target_dec, 0)
    ax.add_artist(plt.Circle((x, y), 25, color='red', fill=False, lw=1.5))
    for j, c in enumerate(candidates):
        on = j in used
        ax.add_artist(plt.Circle((c['x'], c['y']), 25, color='lime' if on else 'yellow',
                                 fill=False, lw=1.5 if on else 1, ls='-' if on else '--'))
        ax.annotate(str(j), xy=(c['x'], c['y']), xytext=(12, 12), textcoords='offset pixels',
                    color='lime' if on else 'yellow', fontsize=11, fontweight='bold' if on else 'normal')
    for v in vsx_table if vsx_table is not None else []:
        c = SkyCoord(ra=v['RAJ2000'], dec=v['DEJ2000'], unit=(u.deg, u.deg))
        xv, yv = w.all_world2pix(c.ra.deg, c.dec.deg, 0)
        ax.add_artist(plt.Circle((xv, yv), 15, color='magenta', fill=False, lw=1.5))
    ax.set_title(f'{title}: target red, comparison stars in use green, other candidates yellow, '
                 f'variables magenta', fontsize=10)
    plt.show()


def drop_saturating(candidates, ref, paths, pipe):
    """Remove comparison candidates that would trip the photometry's saturation check
    (a pixel above SAT_TRIGGER, or blank pixels at the star) on ANY frame, anywhere
    within SAT_CHECK_RADIUS of the star (its aperture, centroid wander and sky ring).
    Positions go through each frame's WCS, so drift doesn't matter.
    Returns (kept candidates, [(candidate, frames tripped, brightest pixel), ...])."""
    if not candidates:
        return candidates, []
    w0 = WCS(_header(ref)).celestial
    sky = w0.pixel_to_world(np.array([c['x'] for c in candidates]), np.array([c['y'] for c in candidates]))
    hits = np.zeros(len(candidates), int)
    worst = np.zeros(len(candidates))
    r = SAT_CHECK_RADIUS
    for p in paths:
        try:
            data = pipe._get_data(p)
            px, py = WCS(_header(p)).celestial.world_to_pixel(sky)
        except Exception:
            continue
        ny, nx = data.shape
        for i, (x, y) in enumerate(zip(np.atleast_1d(px), np.atleast_1d(py))):
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            ix, iy = int(round(float(x))), int(round(float(y)))
            if not (0 <= ix < nx and 0 <= iy < ny):
                continue
            box = data[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1]
            core = data[max(0, iy - 6):iy + 7, max(0, ix - 6):ix + 7]
            peak = np.nanmax(box) if np.isfinite(box).any() else np.inf
            if peak > SAT_TRIGGER or not np.all(np.isfinite(core)):
                hits[i] += 1
                worst[i] = max(worst[i], peak)
    kept = [c for c, h in zip(candidates, hits) if h == 0]
    removed = [(c, int(h), float(wv)) for c, h, wv in zip(candidates, hits, worst) if h > 0]
    return kept, removed


def choose_comparison_stars(candidates, use=None, exclude=None, n_comp=N_STARS):
    """Indices (into candidates) of the comparison stars to use: the best n_comp
    by S/N, or exactly `use`, or the best n_comp after dropping `exclude`."""
    n = len(candidates)
    if use:
        bad = [j for j in use if not 0 <= j < n]
        if bad:
            raise ValueError(f'use={use}: there are only candidates 0-{n - 1}')
        return list(use)
    excl = set(exclude or [])
    return [j for j in range(n) if j not in excl][:n_comp]


def _cloudphot():
    """The cloudphot module (PhotStars/cloudphot/cloudphot.py)."""
    import sys
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cloudphot')
    if here not in sys.path:
        sys.path.insert(0, here)
    import cloudphot
    return cloudphot


def _trans_fraction(trans):
    """90 or 0.9 -> 0.9"""
    if trans is None:
        return None
    t = float(trans)
    t = t / 100 if t > 1 else t
    if not 0 <= t <= 1:
        raise ValueError(f'trans={trans}: give a transparency like 90 (percent) or 0.9 (0 = keep every frame)')
    return t


# ------------------------------------------------------------------ main entry

def run_photstars(folder, star, filters=None, date=None, out=None, period=None, phase_zero=None,
                  simbad=None,
                  use=None, exclude=None, check_only=False, trans=None, n_comp=N_STARS,
                  show_plots=True, rdnoise=RDNOISE, gain=GAIN, aperture_radius=AP_R,
                  annulus_inner=AN_I, annulus_outer=AN_O, aperture_fwhm=AP_FWHM, aperture_min=AP_MIN,
                  combine=COMBINE):
    """
    folder:     folder with the images (subfolders are searched too)
    star:       star name; its images are found by file name (ignoring case and spaces,
                _ - + .), and it names the results folder
    simbad:     the star's name in SIMBAD, if different from the one in the file names
                (e.g. star='J0140', simbad='LAMOST J014048.15+233836.2'); default: star
                (spaces as underscores, any case), else by OBJECT/BLKNAME header
    filters:    e.g. ['g', 'r'] (default: every filter found)
    date:       night to do, YYYY-MM-DD (UT date of its first frame); default: every night found
    out:        where results go (default: <folder>/photstars_<star>_<date>/)
    period, phase_zero: to phase-fold the light curves (both needed)
    use:        comparison stars to use, by their number in the check plot, e.g. [0, 1, 3, 5, 7]
    exclude:    comparison stars to drop, e.g. [2, 4]; the next best fill in
    check_only: stop after the check plot (to look at the candidates before choosing)
    trans:      keep only frames with at least this transparency, e.g. 90 (percent) or 0.9;
                default (None): drop below 50% (TRANS_FLOOR), label 50-80% and 80-90%;
                0 = keep every frame. With combine='sum' the default keeps every frame;
                None = keep every frame
    n_comp:     number of comparison stars (default 5; ignored when `use` lists them)
    show_plots: show figures (notebook); False = only save them (terminal)
    combine:    'robust' (default: the plain sum of the comparison stars, but dropping a star
                that misbehaves all night and leaving one out of single bad frames) or 'sum'
                (the old plain sum; --plainsum)
    Returns a list with one dict per night: title, output folder, config, reference image.
    """
    import createconfig as cc
    import configs as cfg
    import check as chk
    from photplotlib import PhotometryPipeline, LightCurvePlotter

    folder = os.path.abspath(os.path.expanduser(folder))
    trans = _trans_fraction(trans)
    # default cut: TRANS_FLOOR, except with the plain sum (the old behaviour: keep everything)
    trans_default = trans is None
    if trans_default:
        trans = TRANS_FLOOR if combine != 'sum' else None
    if trans is not None and trans <= 0:
        trans = None                      # --trans 0: keep every frame
    lookup = simbad or star          # the name SIMBAD is asked about
    print(f'PhotStars (auto): {star} in {folder}' + (f' (SIMBAD: {lookup})' if simbad else ''))
    paths = find_star_images(folder, star)
    if not paths:
        examples = []
        for root, dirs, names in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith('.') and not d.startswith('photstars_')]
            examples += [n for n in names if n.lower().endswith(IMAGE_ENDINGS)]
            if len(examples) >= 5:
                break
        hint = ('\n  Image names here look like:\n    ' + '\n    '.join(sorted(examples)[:5])
                if examples else '\n  (no FITS images found in that folder at all)')
        raise FileNotFoundError(
            f"No images of '{star}' found in {folder} (file names searched ignoring case and "
            f"spaces/_/-/+/.).{hint}\n  If the files use a shorter name, give that as the star "
            f"and the full name with --simbad, e.g. photstars \"J0140\" --simbad \"LAMOST J014048.15+233836.2\"")
    frames = describe_images(paths)
    if filters:
        filters = [filters] if isinstance(filters, str) else list(filters)
        frames = [f for f in frames if f['filter'] in filters]
    nights = sorted({f['night'] for f in frames})
    if date:
        if date not in nights:
            raise ValueError(f"No images of '{star}' from {date}; nights found: {', '.join(nights) or 'none'}")
        nights = [date]
    if (use or exclude) and len(nights) > 1:
        raise ValueError('The comparison-star numbers belong to one night\'s reference image: '
                         f"give a date too (nights found: {', '.join(nights)})")
    for n in nights:
        fs = [f for f in frames if f['night'] == n]
        counts = ', '.join(f"{b}: {sum(f['filter'] == b for f in fs)}" for b in sorted({f['filter'] for f in fs}))
        print(f'  night {n}: {len(fs)} images ({counts})')

    # Target position (also used to check the reference image has the star on it)
    src, target_ra, target_dec = cc.find_target(lookup, obstime=nights[0])   # proper motion to the night observed
    phased = bool(period) and phase_zero is not None
    plots = _Plots(show_plots)
    done = []

    for night in nights:
        fs = [f for f in frames if f['night'] == night]
        bands = [b for b in (filters or sorted({f['filter'] for f in fs})) if any(f['filter'] == b for f in fs)]
        title = re.sub(r'[^\w.+-]', '_', star.strip().replace(' ', '_')) + '_' + night
        outdir = os.path.abspath(os.path.expanduser(out)) if out else os.path.join(folder, f'photstars_{title}')
        os.makedirs(outdir, exist_ok=True)
        print(f'\n=== {title}: filters {", ".join(bands)} -> {outdir}')

        images = {b: [f['path'] for f in fs if f['filter'] == b] for b in bands}
        pipe = _AutoPipeline(images, file_dir=outdir, star_list_pix=[], target_name=lookup,
                             rdnoise=rdnoise, aperture_radius=aperture_radius,
                             annulus_inner=annulus_inner, annulus_outer=annulus_outer, gain=gain,
                             aperture_fwhm=aperture_fwhm, aperture_min=aperture_min,
                             comp_combine=combine, comp_rms_cut=COMP_RMS_CUT,
                             comp_frame_clip=COMP_FRAME_CLIP)

        # Reference image: the sharpest frame
        print('  Choosing the reference image (sharpest frame):')
        ref, ref_fwhm = pick_reference(fs, pipe, target_ra, target_dec)
        if ref is None:
            print(f'  No usable reference image for {night} (no frame with a WCS and the star on it); skipping')
            continue
        print(f'  Reference image: {os.path.basename(ref)} (FWHM {ref_fwhm:.2f} px)')

        # Comparison-star candidates (createconfig's ranking), then the ones to use
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            candidates = cc.find_comparison_stars(target_ra, target_dec, src, ref, max(N_CANDIDATES, n_comp + 5) + 10,
                                                  EDGE_BUFFER, MIN_SEP_TARGET, COMP_AP_R, SAT_LIMIT,
                                                  n_use=n_comp)
        print('  ' + buf.getvalue().split('\nTop')[0].strip().replace('\n', '\n  '))
        # never pick a star that would trip the saturation check on any frame of the night
        # every frame of the night, whatever --filters says, so star numbers don't change
        # between a --check run and a later --use/--exclude run with other filters
        night_paths = [f['path'] for f in fs]
        candidates, removed = drop_saturating(candidates, ref, night_paths, pipe)
        for c, h, peak in removed:
            print(f"  Not using the star at ({c['x']:.0f}, {c['y']:.0f}), G={c['gmag']:.2f}: it would trip the "
                  f"saturation check on {h} of {len(night_paths)} frames "
                  + (f"(up to {peak:.0f} ADU within {SAT_CHECK_RADIUS} px)" if np.isfinite(peak)
                     else "(blank pixels at the star)"))
        candidates = candidates[:max(N_CANDIDATES, n_comp + 5)]
        if len(candidates) == 0:
            print('  No comparison stars found; skipping this night')
            continue
        used = choose_comparison_stars(candidates, use=use, exclude=exclude, n_comp=n_comp)
        how = f'use={list(use)}' if use else (f'exclude={list(exclude)}' if exclude else 'best by S/N')
        print(f'  Comparison-star candidates ({how}; * = in use):')
        for k, c in enumerate(candidates):
            print(f"    [{k:2d}] ({c['x']:7.1f}, {c['y']:7.1f})  G={c['gmag']:5.2f}  "
                  f"BP-RP={c.get('bp_rp', float('nan')):5.2f}  SNR={c['snr']:7.1f}{'  *' if k in used else ''}")
        with open(os.path.join(outdir, f'{title}_comparison_candidates.csv'), 'w') as fh:
            fh.write('number,x,y,Gmag,bp_rp,snr,peak,used\n')
            for k, c in enumerate(candidates):
                fh.write(f"{k},{c['x']:.4f},{c['y']:.4f},{c['gmag']:.3f},{c.get('bp_rp', float('nan')):.3f},"
                         f"{c['snr']:.2f},{c.get('peak', float('nan')):.0f},{int(k in used)}\n")
        comp_stars = [candidates[k] for k in used]
        config_path = cc.write_config(comp_stars, lookup, period or 0, phased,
                                      phase_zero if phase_zero is not None else 0, ref, outdir + os.sep)
        config_data = cfg.load_config(config_path, night)
        pipe.star_list_pix = config_data['STAR_COORDS']
        pipe.ref_image = ref

        # Check plot of the reference image (saved, so you can confirm the stars)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                t_ra, t_dec, _, _, vsx_table = chk.get_target_coordinates(lookup, ref)
        except Exception:      # e.g. no known variables in the field
            t_ra, t_dec, vsx_table = target_ra, target_dec, []
        with plots.capture(os.path.join(outdir, f'{title}_reference_check.png')):
            plot_check(ref, star, t_ra, t_dec, candidates, used, vsx_table, title)
        if check_only:
            print(f'\n  Stopped after the check plot (check_only). To change the comparison stars, '
                  f'rerun with exclude=[...] or use=[...] (terminal: --exclude 2,4 / --use 0,1,3,5,7) '
                  f'and date={night!r}.')
            done.append({'title': title, 'out': outdir, 'config': config_path, 'reference': ref,
                         'candidates': candidates, 'used': used})
            continue

        # Photometry, as in photstars26
        cp = _cloudphot()
        used_bands = []
        for b in bands:
            print(f'\n  Photometry, filter {b} ({len(images[b])} images)')
            results_csv = os.path.join(outdir, f'{title}Results_{b}.csv')
            with plots.capture(None):
                pipe.perform_var_fwhm_phot(b, save_ref_star_coords=False, display_apertures=False,
                                           save=True, plot=False, errorshow=True, title=title)

            # Transparency of every frame (from this pass on all frames), and the cloud plot
            allf = pd.read_csv(results_csv)
            # exposure times from the headers, so transparency is flux per second
            exptimes = {f['path']: float(_header(f['path']).get('EXPTIME', np.nan)) for f in fs if f['filter'] == b}
            allf['exptime'] = allf['file'].map(exptimes)
            tr, _, _ = cp.cloud_numbers(allf, exptime=None if allf['exptime'].isna().any() else allf['exptime'])
            keep = (tr >= trans) if trans is not None else pd.Series(True, index=allf.index)
            # Labels for the kept frames: from the cut (or 0) up to 80%, and 80-90%
            lo_lab, hi_lab = TRANS_LABELS
            floor = f'{trans:.0%}' if trans is not None else ''
            names = {lo_lab: f'{floor}-{lo_lab:.0%}' if floor else f'<{lo_lab:.0%}',
                     hi_lab: f'{lo_lab:.0%}-{hi_lab:.0%}'}
            def label(t, kept):
                if not kept:
                    return f'dropped (<{trans:.0%})'
                for lev in (lo_lab, hi_lab):
                    if t < lev:
                        return names[lev]
                return ''
            cloud = pd.Series([label(t, k) for t, k in zip(tr, keep)], index=allf.index)
            pd.DataFrame({'file': allf['file'], 'Julian_Date': allf['Julian_Date'], 'exptime': allf['exptime'],
                          'transparency': tr.round(4), 'cloud': cloud, 'used': keep.astype(int)}).to_csv(
                os.path.join(outdir, f'{title}_transparency_{b}.csv'), index=False)

            # Cloud plot (every frame): grey = dropped, orange = up to 80%, yellow = 80-90%
            bands_ = [(trans, '0.6', 'dropped')] if trans is not None else []
            bands_ += [(lev, col, names[lev]) for lev, col in ((lo_lab, '#f4b183'), (hi_lab, '#fde3a7'))
                       if trans is None or lev > trans]
            # (all frames, written under the Results file's own name in a temporary folder so
            # the plot is titled properly)
            import tempfile, shutil
            tmpd = tempfile.mkdtemp()
            all_csv = os.path.join(tmpd, os.path.basename(results_csv))
            allf.to_csv(all_csv, index=False)
            try:
                png = cp.cloud_plot(all_csv, out=outdir, show=False, bands=bands_)
                os.replace(png, os.path.join(outdir, f'{title}_cloud_{b}.png'))
            except Exception as e:
                print(f'  (cloud plot not made: {e})')
            shutil.rmtree(tmpd, ignore_errors=True)

            # Summary
            n_keep, n_all = int(keep.sum()), len(allf)
            if trans is None:
                how = 'kept every frame' + (' (--plainsum)' if combine == 'sum' and trans_default else '')
            else:
                how = (f'dropped {n_all - n_keep} of {n_all} below {trans:.0%}'
                       + (' (default)' if trans_default else '') + f', lowest {tr.min():.0%}')
            counts = [(names[lev], int((cloud == names[lev]).sum())) for lev in (lo_lab, hi_lab)
                      if trans is None or lev > trans]
            counts = [(n_, k) for n_, k in counts if k]
            if counts:
                print(f'  Transparency: {how}. Kept but labelled: '
                      + ', '.join(f'{k} at {n_}' for n_, k in counts)
                      + " (shaded in the cloud plot, 'cloud' column in the Results CSV;"
                      + f' --trans {int(round(100 * hi_lab))} would drop them)')
            else:
                print(f'  Transparency: {how}. All {n_keep} kept frames at {hi_lab:.0%} or better')
            if n_keep < 3:
                print(f'  Fewer than 3 clear frames in {b}; skipping this filter')
                continue
            if n_keep < n_all or show_plots:
                if n_keep < n_all:
                    clear = set(allf.loc[keep, 'file'])
                    pipe._images_by_filter[b] = [f for f in images[b] if f in clear]
                    print(f'  Redoing the photometry on the {n_keep} frames kept')
                with plots.capture(None):
                    pipe.perform_var_fwhm_phot(b, save_ref_star_coords=False, display_apertures=False,
                                               save=True, plot=show_plots, errorshow=True, title=title)
            # the transparency and its label, in the Results CSV
            res = pd.read_csv(results_csv)
            lab = dict(zip(allf['file'], cloud)); trv = dict(zip(allf['file'], tr.round(4)))
            res['transparency'] = res['file'].map(trv)
            res['cloud'] = res['file'].map(lab).fillna('')
            res.to_csv(results_csv, index=False)
            used_bands.append(b)
            pipe.calc_ap_ratio(b, large_fwhm=LARGE_FWHM, mean=True, median=False, title=title)
            pipe.find_mags(b, save=True, save_ref_star_coords=False, display_apertures=False, title=title)

        # Light curves (plot_relative saves its own PNG)
        with plots.capture(None):
            LightCurvePlotter.plot_relative(file_dir=outdir, filt=used_bands, title=title, phase=phased,
                                            comp_stars=True, phase_zero=config_data['PHASE_ZERO'],
                                            period=config_data['PERIOD'], save_path=outdir, errorshow=True,
                                            comp_labels=list(used))
        with plots.capture(os.path.join(outdir, f'{title}_absolute.png')):
            LightCurvePlotter.plot_absolute(file_dir=outdir, title=title, filt=used_bands, phase=phased,
                                            phase_zero=config_data['PHASE_ZERO'], period=config_data['PERIOD'])
        pipe.clear_cache()
        if not used_bands:
            print('  No filter had enough clear frames; no light curves')
            continue
        done.append({'title': title, 'out': outdir, 'config': config_path, 'reference': ref,
                     'candidates': candidates, 'used': used, 'trans': trans})
        print(f'\n  Done: results in {outdir}')
    return done


def _make_auto_pipeline():
    from photplotlib import PhotometryPipeline

    class AutoPipeline(PhotometryPipeline):
        """PhotometryPipeline that uses exactly the images it is given for each
        filter (instead of every *_<filter>_* file in file_dir)."""

        def __init__(self, images_by_filter, **kwargs):
            super().__init__(**kwargs)
            self._images_by_filter = images_by_filter

        def _load_images(self, filt):
            return sorted(self._images_by_filter.get(filt, []))
    return AutoPipeline


def _AutoPipeline(images, **kwargs):
    return _make_auto_pipeline()(images, **kwargs)


# ------------------------------------------------------------------ terminal

def main(argv=None):
    import argparse
    import matplotlib
    matplotlib.use('Agg')          # terminal: save plots instead of opening windows
    p = argparse.ArgumentParser(
        description='PhotStars with everything worked out from the images: give a folder and a star.')
    p.add_argument('folder', nargs='?', default='.', help='folder with the images (default: this folder)')
    p.add_argument('star', nargs='?', help='star name, e.g. "PT Per" (asked for if not given); '
                                           'used to find the images by file name')
    p.add_argument('--simbad', help="the star's name in SIMBAD, if the file names use a shorter one")
    p.add_argument('--filters', help='comma-separated, e.g. g,r (default: all found)')
    p.add_argument('--date', help='only this night, YYYY-MM-DD (UT date of its first frame)')
    p.add_argument('--out', help='output folder (default: <folder>/photstars_<star>_<date>/)')
    p.add_argument('--period', type=float, help='period in days, to phase-fold (needs --phase-zero)')
    p.add_argument('--phase-zero', type=float, help='JD of phase zero')
    p.add_argument('--check', action='store_true', help='stop after the check plot (look at the comparison stars)')
    p.add_argument('--use', help='comparison stars to use, by number in the check plot, e.g. 0,1,3,5,7')
    p.add_argument('--exclude', help='comparison stars to drop, e.g. 2,4 (next best fill in)')
    p.add_argument('--ncomp', type=int, default=N_STARS, help=f'number of comparison stars (default {N_STARS})')
    p.add_argument('--trans', type=float, help='keep only frames with at least this transparency, '
                                               'e.g. 90 (percent); default: drop below 50%% and label '
                                               '50-80%% and 80-90%%; 0 = keep every frame')
    p.add_argument('--plainsum', action='store_true',
                   help='combine the comparison stars by a plain sum (the old way) instead of the '
                        'robust version that drops misbehaving stars')
    a = p.parse_args(argv)
    star = a.star or input('Star (as SIMBAD knows it): ').strip()
    filters = [f.strip() for f in a.filters.split(',')] if a.filters else None
    nums = lambda t: [int(x) for x in t.split(',') if x.strip()] if t else None
    try:
        done = run_photstars(a.folder, star, filters=filters, date=a.date, out=a.out,
                             period=a.period, phase_zero=a.phase_zero, use=nums(a.use),
                             exclude=nums(a.exclude), check_only=a.check, trans=a.trans, n_comp=a.ncomp,
                             show_plots=False, combine='sum' if a.plainsum else COMBINE,
                             simbad=a.simbad)
    except (ValueError, FileNotFoundError) as e:
        print(f'photstars: {e}')
        return 1
    if not done:
        print('Nothing was done.')
        return 1
    for d in done:
        print(f"{d['title']}: {d['out']}")
    return 0


if __name__ == '__main__':
    import sys
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nStopped.')
        sys.exit(1)
