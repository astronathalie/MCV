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
Sudden bad seeing: a frame whose FWHM jumps to more than 3x the median of the 10 frames
before it is dropped too (--seeing 2 is stricter; --seeing 0 turns it off). So is a frame
whose stars don't fit one telescope shift (a star over 3 px off; e.g. half the image shifted
by a bad readout): --layout 0 turns that off. It needs recentring (not with --no-recenter).
--trans 80 / --trans 90 drops everything below that instead; --trans 0 keeps
every frame; --plainsum (the old behaviour) also keeps every frame. Dropped frames
are measured once, then the photometry is redone without them, so nothing
downstream sees them. Each filter also gets <title>_transparency_<filter>.csv
(every frame, its transparency, label and whether it was used).

Fixed aperture: --aperture 8 measures every star on every frame with an 8 px
radius aperture, instead of one that follows each frame's FWHM (notebook:
fixed_aperture=8).

On the screen: results and warnings. --verbose (-v) prints every step. Everything is in
<title>_log.txt in the results folder either way (each run is added to it).

Results go to <folder>/photstars_<star>_<date>/ : the config file, the CSVs,
the reference-image check plot and the light-curve plots. With a fixed aperture
the folder is photstars_<star>_<date>_ap8/, so the usual results aren't overwritten.
"""
import os
import re
import glob
import datetime
import warnings

import numpy as np
import pandas as pd

import quietlog
from quietlog import detail   # log only, unless --verbose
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
RECENTER = True        # centroid each star on each frame; False (--no-recenter): measure exactly
                       # at the position from each frame's WCS (forced photometry)
TRANS_FLOOR = 0.5      # default: drop frames below this transparency (not with --plainsum)
SEEING_JUMP = 3.0      # default: drop a frame whose FWHM is more than this x the median of the frames
                       # before it (not with --plainsum); 0 = off
LAYOUT_LIMIT = 3.0     # default: drop a frame where a comparison star sits this many px off the night's layout
                       # after the best shift + rotation (half the image shifted, a bad read); 0 = off
SEEING_FRAMES = 10     # how many frames before it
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


def parse_coords(text):
    """(RA, Dec) in degrees if text is a sky position, else None. Takes sexagesimal
    ('02:42:51.2 +56:41:31', '02 42 51.2 +56 41 31', '02h42m51.2s +56d41m31s', RA in hours)
    or decimal degrees ('40.7133 56.6920', '40.7133, 56.6920')."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    t = str(text).strip().replace(',', ' ')
    if not t or re.search(r'[a-ce-gi-lnoq-rt-zA-Z]', t.replace('h', '').replace('m', '').replace('s', '').replace('d', '')):
        return None             # letters other than the h, m, s, d of sexagesimal: a name
    parts = t.split()
    try:
        if len(parts) == 2 and all(re.fullmatch(r'[+-]?\d+(\.\d*)?', x) for x in parts):
            ra, dec = float(parts[0]), float(parts[1])
            if not (0 <= ra < 360 and -90 <= dec <= 90):
                return None
            c = SkyCoord(ra, dec, unit='deg')
        elif len(parts) in (2, 6):
            c = SkyCoord(t, unit=(u.hourangle, u.deg))
        else:
            return None
    except Exception:
        return None
    if not (-90 <= c.dec.deg <= 90):
        return None
    return float(c.ra.deg), float(c.dec.deg)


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
        detail(f"    {os.path.basename(f['path'])}: FWHM {fwhm:.2f} px")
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
                        detail(f'  saved {save_as}')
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

@quietlog.logged('photstars')
def run_photstars(folder, star, filters=None, date=None, out=None, period=None, phase_zero=None,
                  simbad=None, coords=None,
                  use=None, exclude=None, check_only=False, trans=None, n_comp=N_STARS,
                  show_plots=True, rdnoise=RDNOISE, gain=GAIN, aperture_radius=AP_R,
                  annulus_inner=AN_I, annulus_outer=AN_O, aperture_fwhm=AP_FWHM, aperture_min=AP_MIN,
                  combine=COMBINE, recenter=RECENTER, fixed_aperture=None, seeing=None, layout=None,
                  verbose=False):
    """
    folder:     folder with the images (subfolders are searched too)
    star:       star name; its images are found by file name (ignoring case and spaces,
                _ - + .), and it names the results folder
    coords:     the star's RA and Dec, if you'd rather give them than look the star up in
                SIMBAD: '02:42:51.2 +56:41:31' (RA in hours) or '40.7133 56.6920' (degrees).
                The name still finds the files and names the results. A position you give
                gets no proper-motion correction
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
    seeing:     drop frames whose FWHM suddenly jumps to more than this x the median of the 10
                frames before them; default (None): 3 (SEEING_JUMP), or off with combine='sum'; 0 = off
    layout:     drop frames where a star is more than this many px from where the night's layout puts
                it (part of the image shifted); default (None): 3 (LAYOUT_LIMIT), or off with
                combine='sum'; 0 = off. Needs recentring (does nothing with recenter=False)
    n_comp:     number of comparison stars (default 5; ignored when `use` lists them)
    show_plots: show figures (notebook); False = only save them (terminal)
    recenter:   True (default) centroids each star on each frame; False measures exactly at the
                position from each frame's WCS (forced photometry; needs a good WCS)
    fixed_aperture: aperture radius in whole px, the same on every frame, e.g. 8; default (None):
                it follows each frame's FWHM. Results go to a folder ending in _ap8
    combine:    'robust' (default: the plain sum of the comparison stars, but dropping a star
                that misbehaves all night and leaving one out of single bad frames) or 'sum'
                (the old plain sum; --plainsum)
    verbose:    True prints every step; False (default) prints results and warnings only.
                Either way everything goes to <title>_log.txt in the results folder
    Returns a list with one dict per night: title, output folder, config, reference image.
    """
    import createconfig as cc
    import configs as cfg
    import check as chk
    from photplotlib import PhotometryPipeline, LightCurvePlotter

    if fixed_aperture is not None and (fixed_aperture != int(fixed_aperture) or fixed_aperture < 1):
        raise ValueError(f'The fixed aperture radius must be a whole number of pixels, 1 or more '
                         f'(got {fixed_aperture})')
    fixed_aperture = int(fixed_aperture) if fixed_aperture is not None else None
    folder = os.path.abspath(os.path.expanduser(folder))
    trans = _trans_fraction(trans)
    # default cut: TRANS_FLOOR, except with the plain sum (the old behaviour: keep everything)
    trans_default = trans is None
    if trans_default:
        trans = TRANS_FLOOR if combine != 'sum' else None
    if seeing is None:
        seeing = SEEING_JUMP if combine != 'sum' else 0
    if seeing and seeing <= 1:
        raise ValueError(f'seeing must be more than 1 (a frame is dropped when its FWHM is over that many '
                         f'times the usual), or 0 for off (got {seeing:g})')
    if layout is None:
        layout = LAYOUT_LIMIT if combine != 'sum' else 0
    if trans is not None and trans <= 0:
        trans = None                      # --trans 0: keep every frame
    # A position given (no SIMBAD lookup)
    position = parse_coords(coords) if coords else None
    if coords and position is None:
        raise ValueError(f"Couldn't read the coordinates '{coords}': give RA Dec, e.g. "
                         f"'02:42:51.2 +56:41:31' or '40.7133 56.6920'")
    lookup = simbad or star          # the name SIMBAD is asked about (not used with a position)
    print(f'PhotStars (auto): {star} in {folder}'
          + (f' (position given: {position[0]:.5f}, {position[1]:+.5f})' if position
             else f' (looked up as {lookup})' if simbad else ''))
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
    if position is not None:
        from astropy.coordinates import SkyCoord
        target_ra, target_dec = position
        src = SkyCoord(target_ra, target_dec, unit='deg')
        print(f'Target: {star} at ({target_ra:.5f}, {target_dec:+.5f}), as given (no proper-motion correction)')
    else:
        src, target_ra, target_dec = cc.find_target(lookup, obstime=nights[0])   # proper motion to the night observed
    phased = bool(period) and phase_zero is not None
    plots = _Plots(show_plots)
    done = []

    for night in nights:
        fs = [f for f in frames if f['night'] == night]
        bands = [b for b in (filters or sorted({f['filter'] for f in fs})) if any(f['filter'] == b for f in fs)]
        title = re.sub(r'[^\w.+-]', '_', star.strip().replace(' ', '_')) + '_' + night
        outdir = os.path.abspath(os.path.expanduser(out)) if out else os.path.join(
            folder, f'photstars_{title}' + (f'_ap{fixed_aperture}' if fixed_aperture is not None else ''))
        os.makedirs(outdir, exist_ok=True)
        quietlog.log_to(os.path.join(outdir, f'{title}_log.txt'))
        print(f'\n=== {title}: filters {", ".join(bands)} -> {outdir}')
        if fixed_aperture is not None:
            print(f'  Fixed aperture: radius {fixed_aperture} px on every frame')

        images = {b: [f['path'] for f in fs if f['filter'] == b] for b in bands}
        pipe = _AutoPipeline(images, file_dir=outdir, star_list_pix=[], target_name=lookup,
                             rdnoise=rdnoise, aperture_radius=aperture_radius,
                             annulus_inner=annulus_inner, annulus_outer=annulus_outer, gain=gain,
                             aperture_fwhm=aperture_fwhm, aperture_min=aperture_min,
                             comp_combine=combine, comp_rms_cut=COMP_RMS_CUT,
                             comp_frame_clip=COMP_FRAME_CLIP, recenter=recenter,
                             fixed_aperture=fixed_aperture)

        # Reference image: the sharpest frame
        detail('  Choosing the reference image (sharpest frame):')
        ref, ref_fwhm = pick_reference(fs, pipe, target_ra, target_dec)
        if ref is None:
            print(f'  No usable reference image for {night} (no frame with a WCS and the star on it); skipping')
            continue
        print(f'  Reference image: {os.path.basename(ref)} (FWHM {ref_fwhm:.2f} px)')
        if position is not None:       # it's on the image: next time the name is enough
            import mirror_fallback
            mirror_fallback.remember(lookup, target_ra, target_dec, source='your --coords')

        # Comparison-star candidates (createconfig's ranking), then the ones to use
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            candidates = cc.find_comparison_stars(target_ra, target_dec, src, ref, max(N_CANDIDATES, n_comp + 5) + 10,
                                                  EDGE_BUFFER, MIN_SEP_TARGET, COMP_AP_R, SAT_LIMIT,
                                                  n_use=n_comp)
        for line in buf.getvalue().split('\nTop')[0].strip().split('\n'):
            # catalogue-server trouble, and no colour match for the comparison stars, are worth seeing
            (print if '[mirror_fallback]' in line or 'by S/N only' in line else detail)('  ' + line)
        # never pick a star that would trip the saturation check on any frame of the night
        # every frame of the night, whatever --filters says, so star numbers don't change
        # between a --check run and a later --use/--exclude run with other filters
        night_paths = [f['path'] for f in fs]
        candidates, removed = drop_saturating(candidates, ref, night_paths, pipe)
        for c, h, peak in removed:
            detail(f"  Not using the star at ({c['x']:.0f}, {c['y']:.0f}), G={c['gmag']:.2f}: it would trip the "
                   f"saturation check on {h} of {len(night_paths)} frames "
                   + (f"(up to {peak:.0f} ADU within {SAT_CHECK_RADIUS} px)" if np.isfinite(peak)
                      else "(blank pixels at the star)"))
        candidates = candidates[:max(N_CANDIDATES, n_comp + 5)]
        if len(candidates) == 0:
            print('  No comparison stars found; skipping this night')
            continue
        used = choose_comparison_stars(candidates, use=use, exclude=exclude, n_comp=n_comp)
        how = f'use={list(use)}' if use else (f'exclude={list(exclude)}' if exclude else 'best by S/N')
        # the table is what --check is for; otherwise one line
        show = print if check_only else detail
        if not (check_only or verbose):
            print(f"  Comparison stars in use: {', '.join(str(k) for k in used)} ({how}; numbers as in the check plot)")
        show(f'  Comparison-star candidates ({how}; * = in use):')
        for k, c in enumerate(candidates):
            show(f"    [{k:2d}] ({c['x']:7.1f}, {c['y']:7.1f})  G={c['gmag']:5.2f}  "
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
        pipe.target_radec = (target_ra, target_dec)   # already looked up: no more SIMBAD queries

        # Check plot of the reference image (saved, so you can confirm the stars).
        # Known variables: VSX within 20' of the target, the same lookup the comparison-star
        # step uses; if it fails, say so rather than silently marking none.
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        t_ra, t_dec = target_ra, target_dec
        try:
            res = cc.Vizier.query_region(SkyCoord(t_ra, t_dec, unit='deg'), radius=20 * u.arcmin,
                                         catalog='B/vsx')
            vsx_table = res[0] if res else []
            detail(f'  Check plot: {len(vsx_table)} known variable(s) from VSX marked in magenta')
        except Exception as e:
            vsx_table = []
            print(f'  Check plot: could not get the known variables from VSX ({type(e).__name__}: {e}); '
                  f'none marked')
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
            # Sudden jumps in the FWHM (this filter's frames, in time order)
            info = pipe._frame_table(title)
            fwhm = np.array([info.get(os.path.basename(f), {}).get('AP_FWHM', np.nan) for f in allf['file']], dtype=float)
            jumped, usual = np.zeros(len(allf), bool), np.full(len(allf), np.nan)
            if seeing:
                order = np.argsort(allf['Julian_Date'].to_numpy())
                jumped[order], usual[order] = seeing_jumps(fwhm[order], seeing)
            # Frames whose stars don't fit one shift + rotation (part of the image shifted)
            misfit = np.full(len(allf), np.nan)
            if layout and recenter:
                # comparison stars only: a faint target's centroid wanders a pixel or two on noise
                cols = [(f'star_{i}_x', f'star_{i}_y') for i in range(1, 100) if f'star_{i}_x' in allf]
                misfit = layout_misfit(np.stack([allf[list(c)].to_numpy(float) for c in cols], axis=1))
            with np.errstate(invalid='ignore'):
                shifted = (misfit > layout) & ~jumped
            n_clear = int(keep.sum())            # for the Transparency line: the cloud cut on its own
            keep = keep & ~jumped & ~shifted
            # Labels for the kept frames: from the cut (or 0) up to 80%, and 80-90%
            lo_lab, hi_lab = TRANS_LABELS
            floor = f'{trans:.0%}' if trans is not None else ''
            names = {lo_lab: f'{floor}-{lo_lab:.0%}' if floor else f'<{lo_lab:.0%}',
                     hi_lab: f'{lo_lab:.0%}-{hi_lab:.0%}'}
            def label(t, kept, jump, shift=False):
                if shift:
                    return f'dropped (stars >{layout:g} px off the layout)'
                if jump:
                    return f'dropped (FWHM jumped >{seeing:g}x)'
                if not kept:
                    return f'dropped (<{trans:.0%})'
                for lev in (lo_lab, hi_lab):
                    if t < lev:
                        return names[lev]
                return ''
            cloud = pd.Series([label(t, k, j, h) for t, k, j, h in zip(tr, keep, jumped, shifted)], index=allf.index)
            pd.DataFrame({'file': allf['file'], 'Julian_Date': allf['Julian_Date'], 'exptime': allf['exptime'],
                          'transparency': tr.round(4), 'fwhm': fwhm, 'layout_px': np.round(misfit, 2), 'cloud': cloud, 'used': keep.astype(int)}).to_csv(
                os.path.join(outdir, f'{title}_transparency_{b}.csv'), index=False)

            # Cloud plot (every frame but the FWHM jumps): grey = dropped, orange = up to 80%, yellow = 80-90%
            bands_ = [(trans, '0.6', 'dropped')] if trans is not None else []
            bands_ += [(lev, col, names[lev]) for lev, col in ((lo_lab, '#f4b183'), (hi_lab, '#fde3a7'))
                       if trans is None or lev > trans]
            # (all frames, written under the Results file's own name in a temporary folder so
            # the plot is titled properly)
            import tempfile, shutil
            tmpd = tempfile.mkdtemp()
            all_csv = os.path.join(tmpd, os.path.basename(results_csv))
            allf[~jumped & ~shifted].to_csv(all_csv, index=False)      # a FWHM jump can be 10x off and squash the plot
            try:
                said = io.StringIO()      # cloudphot's own summary repeats the Transparency line below
                with contextlib.redirect_stdout(said):
                    png = cp.cloud_plot(all_csv, out=outdir, show=False, bands=bands_)
                detail('  ' + said.getvalue().strip().replace('\n', '\n  '))
                os.replace(png, os.path.join(outdir, f'{title}_cloud_{b}.png'))
            except Exception as e:
                print(f'  (cloud plot not made: {e})')
            shutil.rmtree(tmpd, ignore_errors=True)

            # Summary
            n_keep, n_all = int(keep.sum()), len(allf)
            if trans is None:
                how = 'kept every frame' + (' (--plainsum)' if combine == 'sum' and trans_default else '')
            else:
                how = (f'dropped {n_all - n_clear} of {n_all} below {trans:.0%}'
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
            if jumped.any():
                print(f'  Seeing: dropped {int(jumped.sum())} of {n_all} where the FWHM jumped to over {seeing:g}x the '
                      f'median of the {SEEING_FRAMES} frames before (--seeing 0 keeps them):')
                for k in np.flatnonzero(jumped)[:10]:
                    print(f"    {os.path.basename(allf['file'][k])}: FWHM {fwhm[k]:.1f} px, usually {usual[k]:.1f}")
                if jumped.sum() > 10:
                    print(f'    ... and {int(jumped.sum()) - 10} more (listed in {title}_transparency_{b}.csv)')
            if shifted.any():
                print(f'  Layout: dropped {int(shifted.sum())} of {n_all} where the stars don\'t fit one telescope '
                      f'shift (part of the image shifted?; --layout 0 keeps them):')
                for k in np.flatnonzero(shifted)[:10]:
                    print(f"    {os.path.basename(allf['file'][k])}: a star {misfit[k]:.1f} px off "
                          f"(usually {np.nanmedian(misfit):.2f})")
            if n_keep < 3:
                print(f'  Fewer than 3 clear frames in {b}; skipping this filter')
                continue
            if n_keep < n_all or show_plots:
                if n_keep < n_all:
                    clear = set(allf.loc[keep, 'file'])
                    pipe._images_by_filter[b] = [f for f in images[b] if f in clear]
                    detail(f'  Redoing the photometry on the {n_keep} frames kept')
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
            _print_result(os.path.join(outdir, f'{title}Results_Cal_{b}.csv'), b)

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
        if quietlog.path():
            print(f'  Full log: {os.path.basename(quietlog.path())}')
    return done


def layout_misfit(positions):
    """positions: frames x stars x (x, y), as measured (after recentring). Each frame is fitted to
    the night's median layout with a shift, rotation and scale (no shear: a telescope can't make
    one), and the worst star's misfit (px) is returned per frame; NaN with fewer than 3 stars.
    Normal frames fit to a few tenths of a pixel. A frame where part of the image is shifted
    (a bad readout) or the stars were found in the wrong places doesn't fit."""
    P = np.asarray(positions, dtype=float)
    ref = np.nanmedian(P, axis=0)
    out = np.full(len(P), np.nan)
    for j, p in enumerate(P):
        ok = np.isfinite(p).all(axis=1) & np.isfinite(ref).all(axis=1)
        if ok.sum() < 3:
            continue
        za = ref[ok, 0] + 1j * ref[ok, 1]
        zb = p[ok, 0] + 1j * p[ok, 1]
        ma, mb = za.mean(), zb.mean()
        c = np.vdot(za - ma, zb - mb) / np.vdot(za - ma, za - ma)   # rotation + scale
        out[j] = np.abs(zb - (mb + c * (za - ma))).max()
    return out


def seeing_jumps(fwhm, factor=SEEING_JUMP, n=SEEING_FRAMES):
    """Which frames (in time order) have a FWHM more than factor x the median of the n frames
    before them: a sudden bad frame (a telescope jump, a gust, lost guiding), where the
    centroids and the big aperture can land on other stars. Seeing that worsens slowly, or
    steps up and stays there, soon becomes the new normal and is kept. The first frames, with
    fewer than 3 before them, are compared with the n frames after them instead.
    Returns (True where the frame jumped, the median each was compared with)."""
    f = np.asarray(fwhm, dtype=float)
    usual = np.full(len(f), np.nan)
    for k in range(len(f)):
        near = f[max(0, k - n):k]
        if np.isfinite(near).sum() < 3:
            near = f[k + 1:k + 1 + n]
        if np.isfinite(near).sum() >= 3:
            usual[k] = np.nanmedian(near)
    with np.errstate(invalid='ignore'):
        return f > factor * usual, usual


def _print_result(cal_csv, band):
    """One line on how well the target was detected in this filter, and a warning if
    images have no zero point."""
    cal = pd.read_csv(cal_csv)
    n = len(cal)
    if not n:
        return
    snr = cal['target_flux'] / cal['target_error']
    line = f"  Target in {band}: above 3 sigma on {int((snr >= 3).sum())} of {n} frames"
    negative = int((cal['target_flux'] < 0).sum())
    if negative:
        line += f', negative flux on {negative} (kept)'
    if 'target_mag' in cal and cal['target_mag'].notna().any():
        line += f"; median magnitude of those above 3 sigma {cal['target_mag'].median():.2f}"
    print(line)
    no_zp = int(cal['star_1_mag'].isna().sum()) if 'star_1_mag' in cal else n
    if no_zp:
        print(f'  WARNING: {no_zp} of {n} frames have no zero point (ZMAG), so no calibrated magnitudes: '
              f'run calczp --rewrite on them')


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
    p.add_argument('--coords', help='the star\'s RA and Dec, instead of looking it up by name, e.g. '
                                    '"02:42:51.2 +56:41:31" or "40.7133 56.6920" (the name still finds the files). Remembered: later runs need only the name')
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
    p.add_argument('--seeing', type=float, metavar='X',
                   help=f'drop a frame if its FWHM suddenly jumps to more than X times the median of the '
                        f'{SEEING_FRAMES} frames before it (default {SEEING_JUMP:g}; 0 = keep them)')
    p.add_argument('--layout', type=float, metavar='PX',
                   help=f'drop a frame if a star is more than PX pixels from where the night\'s layout puts it '
                        f'after the best shift and rotation, e.g. half the image shifted '
                        f'(default {LAYOUT_LIMIT:g}; 0 = keep them; needs recentring)')
    p.add_argument('--no-recenter', action='store_true',
                   help="don't centroid the stars: measure exactly at each frame's WCS position "
                        "(forced photometry; needs a good WCS)")
    p.add_argument('--aperture', type=int, metavar='PIX',
                   help="fixed aperture radius in whole pixels, the same on every frame, e.g. 8 "
                        "(default: follows each frame's FWHM); results go to a folder ending in _ap8")
    p.add_argument('-v', '--verbose', action='store_true',
                   help='print every step (default: results and warnings; everything is in <title>_log.txt '
                        'in the results folder either way)')
    p.add_argument('--plainsum', action='store_true',
                   help='combine the comparison stars by a plain sum (the old way) instead of the '
                        'robust version that drops misbehaving stars')
    a = p.parse_args(argv)
    coords = a.coords
    if a.star:
        star = a.star
    else:
        star = input('Star name: ').strip()
        if coords is None:
            coords = input('RA Dec (press Enter to look it up in SIMBAD): ').strip() or None
    filters = [f.strip() for f in a.filters.split(',')] if a.filters else None
    nums = lambda t: [int(x) for x in t.split(',') if x.strip()] if t else None
    try:
        done = run_photstars(a.folder, star, filters=filters, date=a.date, out=a.out,
                             period=a.period, phase_zero=a.phase_zero, use=nums(a.use),
                             exclude=nums(a.exclude), check_only=a.check, trans=a.trans, seeing=a.seeing, layout=a.layout, n_comp=a.ncomp,
                             show_plots=False, combine='sum' if a.plainsum else COMBINE,
                             recenter=not a.no_recenter, fixed_aperture=a.aperture, verbose=a.verbose,
                             simbad=a.simbad, coords=coords)
    except (ValueError, FileNotFoundError) as e:
        print(f'photstars: {e}')
        return 1
    if not done:
        print('Nothing was done.')
        return 1
    for d in done if a.check else []:      # otherwise already said (Done: results in ...)
        print(f"{d['title']}: {d['out']}")
    return 0


if __name__ == '__main__':
    import sys
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nStopped.')
        sys.exit(1)
