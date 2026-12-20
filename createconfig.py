from quietlog import detail
import mirror_fallback  # noqa: F401  (SIMBAD/VizieR: CDS, then Harvard, then South Africa)
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier
from astroquery.gaia import Gaia
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.stats import SigmaClip
from astropy.io import fits
from astropy.wcs import WCS
from photutils.aperture import CircularAperture, CircularAnnulus, ApertureStats
import astropy.units as u
import numpy as np
import configparser


def _pm(result, key):
    """Proper motion from a SIMBAD row in mas/yr; 0 where SIMBAD has none (a masked or
    missing value would otherwise turn the whole position into NaN)."""
    try:
        v = result[key][0]
        if np.ma.is_masked(v) or not np.isfinite(float(v)):
            return 0.0
        return float(v)
    except (KeyError, TypeError, ValueError):
        return 0.0


def find_target(TARGET, obstime=None):
    """Position of TARGET (SIMBAD, else other catalogues: mirror_fallback.simbad_object), moved by its proper motion to obstime (the date of the
    observations: a Time or anything Time() reads, e.g. '2026-11-29'; default: now)."""
    result = mirror_fallback.simbad_object(TARGET)
    if result is None:
        raise ValueError(f"couldn't find '{TARGET}' by name (tried SIMBAD, Gaia alerts, VSX, the CV catalogue "
                         f"and Sesame); give its position once with --coords and it's remembered")
    src = SkyCoord(
        ra=result['ra'][0], dec=result['dec'][0],
        unit=(u.deg, u.deg),
        pm_ra_cosdec=_pm(result, 'pmra')*u.mas/u.yr,
        pm_dec=_pm(result, 'pmdec')*u.mas/u.yr,
        obstime=Time('J2000.0'), frame='icrs'
    )
    when = Time.now() if obstime is None else Time(obstime)
    current = src.apply_space_motion(new_obstime=when)
    target_ra = current.ra.deg
    target_dec = current.dec.deg
    print(f"Target: {TARGET} ({target_ra:.5f}, {target_dec:.5f})")
    return src, target_ra, target_dec

# Comparison stars: the brightest well-exposed stars, preferring the target's colour.
PEAK_FRACTION = 1.0               # a star's peak (on the reference image) must stay below this x SAT_LIMIT.
                                  # SAT_LIMIT (35000) is already about half the camera's full scale, which
                                  # leaves room for frames at lower airmass or in better seeing
CHECK_RADIUS = 25                 # px around a star whose peak is checked: the photometry's aperture,
                                  # centroid wander and sky ring all fit inside, so a bright neighbour counts
COLOUR_WINDOWS = (0.3, 0.5, 1.0)  # |BP-RP - target's BP-RP| windows tried in turn (mag)
COLOUR_MIN_SNR = 1.0              # a star counts toward a colour window only if its S/N is at least
                                  # this x the target's, so colour never pulls in faint stars


def _bp_rp(gaia):
    """Gaia BP-RP colour per source (NaN where missing), from whichever columns VizieR gave."""
    cols = gaia.colnames
    if 'BP-RP' in cols:
        c = gaia['BP-RP']
    elif 'BPmag' in cols and 'RPmag' in cols:
        c = gaia['BPmag'] - gaia['RPmag']
    else:
        return np.full(len(gaia), np.nan)
    return np.array(np.ma.filled(np.ma.asarray(c, dtype=float), np.nan), dtype=float)


def find_comparison_stars(target_ra, target_dec, src, REF_IMAGE_NAME, N_STARS, EDGE_BUFFER, MIN_SEP_TARGET, AP_R, SAT_LIMIT,
                          n_use=5, peak_fraction=PEAK_FRACTION, colour_windows=COLOUR_WINDOWS,
                          colour_min_snr=COLOUR_MIN_SNR):
    """Comparison-star candidates, best first (N_STARS of them; the first n_use get used).

    Any Gaia star in the field qualifies (no magnitude window) if it is away from the
    edges and the target, not a known VSX variable, and its peak on the reference image
    stays below peak_fraction x SAT_LIMIT. Among those, stars close to the target's
    BP-RP colour come first: the tightest window in colour_windows that holds at least
    n_use stars with S/N >= colour_min_snr x the target's; within it, and after it, stars
    are ranked by S/N. Without a Gaia colour for the target, or too few such stars in
    every window, it's S/N alone."""
    hdulist = fits.open(REF_IMAGE_NAME)
    try:
        plotdata = hdulist[1].data
        plothdr = hdulist[1].header
    except Exception:
        plotdata = hdulist[0].data
        plothdr = hdulist[0].header
    hdulist.close()
    plotwcs = WCS(plothdr)
    ny, nx = plotdata.shape

    # ---- QUERY VSX FOR KNOWN VARIABLES ----
    Vizier.ROW_LIMIT = -1
    vsx_result = Vizier.query_region(src, radius=20*u.arcmin, catalog="B/vsx")
    if vsx_result:
        vsx_coords = SkyCoord(ra=vsx_result[0]['RAJ2000'], dec=vsx_result[0]['DEJ2000'], unit='deg')
        print(f"VSX: {len(vsx_coords)} known variables in field")
    else:
        vsx_coords = None
        print("No known variables in field")
    # ---- Overide radius of search ---
    # Change RADIUS to change the search radius
    # for the comparison stars

    RADIUS = 15*u.arcmin

    # ---- QUERY VIZIER ----
    Gaia.ROW_LIMIT = 1000
    field_center = SkyCoord(target_ra, target_dec, unit='deg')
    # gaia_query = Gaia.cone_search_async(field_center, radius=RADIUS)
    # gaia = gaia_query.get_results()
    Vizier.ROW_LIMIT = -1
    result = Vizier.query_region(field_center, radius=15*u.arcmin, catalog="I/355/gaiadr3")
    gaia = result[0]
    print(f"Gaia: {len(gaia)} sources in field")

    gaia_sc = SkyCoord(ra=gaia['RA_ICRS'], dec=gaia['DE_ICRS'], unit='deg')
    gaia_x, gaia_y = plotwcs.wcs_world2pix(gaia_sc.ra.deg, gaia_sc.dec.deg, 0)
    target_x, target_y = plotwcs.wcs_world2pix(target_ra, target_dec, 0)

    colour = _bp_rp(gaia)
    seps = gaia_sc.separation(field_center)
    target_match_idx = int(np.argmin(seps))
    target_gmag = float(gaia['Gmag'][target_match_idx])
    target_colour = colour[target_match_idx] if seps[target_match_idx] < 3 * u.arcsec else np.nan
    print(f"Target G = {target_gmag:.2f}" + (f", BP-RP = {target_colour:.2f}" if np.isfinite(target_colour)
                                             else " (no Gaia colour for the target)"))
    peak_max = peak_fraction * SAT_LIMIT

    # ---- FILTER AND RANK ----
    sigclip = SigmaClip(sigma=3., maxiters=10)
    candidates = []

    for i in range(len(gaia)):
        x, y = float(gaia_x[i]), float(gaia_y[i])

        if x < EDGE_BUFFER or x > nx - EDGE_BUFFER or y < EDGE_BUFFER or y > ny - EDGE_BUFFER:
            continue
        if np.hypot(x - float(target_x), y - float(target_y)) < MIN_SEP_TARGET:
            continue
        if vsx_coords is not None:
            sep = gaia_sc[i].separation(vsx_coords)
            if sep.min() < 5 * u.arcsec:
                continue

        ix, iy = int(round(x)), int(round(y))
        r = max(AP_R, CHECK_RADIUS)
        stamp = plotdata[max(0,iy-r):iy+r+1, max(0,ix-r):ix+r+1]
        core = plotdata[max(0,iy-6):iy+7, max(0,ix-6):ix+7]
        if stamp.size == 0 or core.size == 0 or not np.all(np.isfinite(core)):
            continue        # off the image, or blank (NaN) pixels at the star: saturated or masked
        if np.nanmax(stamp) > peak_max:
            continue        # it, or a neighbour within CHECK_RADIUS, is too bright

        ap = CircularAperture((x, y), r=AP_R)
        an = CircularAnnulus((x, y), r_in=AP_R+10, r_out=AP_R+15)
        bkg_stats = ApertureStats(plotdata, an, sigma_clip=sigclip)
        ap_stats = ApertureStats(plotdata, ap)

        source_sum = ap_stats.sum - bkg_stats.median * ap.area
        noise = np.sqrt(ap_stats.sum + ap.area * bkg_stats.std**2)

        if source_sum <= 0 or noise <= 0:
            continue

        snr = source_sum / noise
        candidates.append({'x': x, 'y': y, 'snr': snr, 'gmag': float(gaia['Gmag'][i]),
                           'bp_rp': float(colour[i]), 'peak': float(np.nanmax(stamp))})

    candidates = sorted(candidates, key=lambda c: c['snr'], reverse=True)

    # the target's own S/N, measured the same way, sets the floor for the colour preference
    tap = CircularAperture((float(target_x), float(target_y)), r=AP_R)
    tan = CircularAnnulus((float(target_x), float(target_y)), r_in=AP_R+10, r_out=AP_R+15)
    tsum = ApertureStats(plotdata, tap).sum
    tsrc = tsum - ApertureStats(plotdata, tan, sigma_clip=sigclip).median * tap.area
    tnoise = np.sqrt(max(tsum, 0) + tap.area * ApertureStats(plotdata, tan, sigma_clip=sigclip).std**2)
    target_snr = tsrc / tnoise if tnoise > 0 and tsrc > 0 else 0.0
    snr_floor = colour_min_snr * target_snr

    # colour preference: the tightest window holding at least n_use good stars goes first
    def in_window(c, wdw):
        return (np.isfinite(c['bp_rp']) and abs(c['bp_rp'] - target_colour) <= wdw
                and c['snr'] >= snr_floor)
    window = None
    if np.isfinite(target_colour):
        for wdw in colour_windows:
            if sum(in_window(c, wdw) for c in candidates) >= n_use:
                window = wdw
                break
    if window is not None:
        close = [c for c in candidates if in_window(c, window)]
        candidates = close + [c for c in candidates if c not in close]
        print(f"Comparison stars: colour within {window} mag of the target's BP-RP and S/N at least "
              f"{snr_floor:.0f} ({len(close)} such stars), then by S/N; peak below {peak_max:.0f} ADU")
    else:
        why = ('colour preference off' if not colour_windows
               else 'no Gaia colour for the target' if not np.isfinite(target_colour)
               else f'fewer than {n_use} stars within {colour_windows[-1]} mag of its colour with S/N >= {snr_floor:.0f}')
        print(f"Comparison stars: by S/N only ({why}); peak below {peak_max:.0f} ADU")
    comp_stars = candidates[:N_STARS]

    # ---- OVERRIDE: uncomment below to manually exclude or pick stars ----
    # The candidates list is ranked by SNR. Indices shown in printout above.
    #
    # Option A: exclude specific stars by index, auto-fill from next best
    # EXCLUDE = [1,4,5,6,7]
    # comp_stars = [c for j, c in enumerate(candidates[:N_STARS + len(EXCLUDE)]) if j not in EXCLUDE][:N_STARS]
    #
    # Option B: hand-pick which candidates to use
    # USE = [0, 1, 3, 5, 7]
    # comp_stars = [candidates[i] for i in USE]

    print(f"\nTop 15 candidates (first {n_use} auto-selected with *):")
    for j, s in enumerate(candidates[:15]):
        marker = " *" if j < n_use else ""
        print(f"  [{j}] ({s['x']:.2f}, {s['y']:.2f})  G={s['gmag']:.2f}  BP-RP={s['bp_rp']:.2f}  "
              f"SNR={s['snr']:.1f}  peak={s['peak']:.0f}{marker}")

    return comp_stars

def write_config(comp_stars, TARGET, PERIOD, IS_PHASE, PHASE_ZERO, REF_IMAGE_NAME, output):
    TARGET_NAME = TARGET.replace(' ', '_')
    star_coords = [f"{s['x']:.4f}" + "," + f"{s['y']:.4f}" for s in comp_stars]
    # Flatten to single comma-separated list: x1,y1,x2,y2,...
    STARS = ','.join(star_coords)

    config = configparser.ConfigParser()
    config['Target'] = {'Target': TARGET_NAME, 'Period': str(PERIOD), 'Is Phase': str(IS_PHASE), 'Phase zero': str(PHASE_ZERO)}
    config['Reference'] = {'Ref image': REF_IMAGE_NAME, 'Ref stars': STARS}

    config_path = output + TARGET_NAME + '_config.ini'
    with open(config_path, 'w') as configfile:
        config.write(configfile)

    detail(f"\nConfig saved to {config_path}")

    return config_path
