import os
from astropy import wcs
from astropy.io import fits
from astropy.wcs import WCS
import glob
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings('ignore')
from astroquery.sdss import SDSS
from astropy import units as u
from astropy.table import Table, QTable
from astropy.coordinates import SkyCoord
import mirror_fallback  # noqa: F401  (SIMBAD/VizieR: CDS, then Harvard, then South Africa)
from astroquery.vizier import Vizier
from astropy.coordinates import Angle
from astropy.stats import sigma_clipped_stats
from photutils.aperture import aperture_photometry
from photutils.aperture import CircularAperture, CircularAnnulus
from photutils.detection import DAOStarFinder
from photutils.aperture import SkyCircularAperture
import random as random
import math
from scipy.optimize import curve_fit

import quietlog
from quietlog import detail, once   # detail: log only (screen with --verbose); once: repeats go to the log

SDSS_BANDS = ('u', 'g', 'r', 'i', 'z')

# File types to pick up when given a folder (.fz = fpack-compressed)
FITS_EXTENSIONS = ('.fits', '.fit', '.fts', '.fits.fz', '.fit.fz', '.fts.fz')


def image_hdu_index(hdul):
    """Index of the HDU holding the image: 0 for plain FITS, 1 for .fz
    files (their primary HDU is empty and the image lives in a compressed
    extension, along with the real header: WCS, FILTER, EXPTIME...)."""
    for i, hdu in enumerate(hdul):
        if hdu.is_image and hdu.header.get('NAXIS', 0) >= 2:
            return i
    raise ValueError("No image data found in file")


def read_image_header(path):
    """The header that goes with the image (works for .fits and .fts.fz)."""
    with fits.open(path) as hdul:
        return hdul[image_hdu_index(hdul)].header.copy()


def update_image_header(path, set_cards=None, remove=()):
    """Change keywords in the image's own header, in place (works for .fz too).

    For .fz files this edits the compressed table's header directly, so the
    pixels are never decompressed and recompressed. (Going through astropy's
    normal compressed-image route re-quantizes float images on every save,
    which slightly changes the pixel values each time.)"""
    with fits.open(path, mode="update", disable_image_compression=True) as hdul:
        idx = next((i for i, h in enumerate(hdul) if h.header.get('ZIMAGE')), None)
        if idx is None:
            idx = image_hdu_index(hdul)
        hdr = hdul[idx].header
        for key, value in (set_cards or {}).items():
            hdr[key] = value
        for key in remove:
            hdr.pop(key, None)

# The zero point is always computed with the slope held at 1 (sigma-clipped
# mean of catalogue - instrumental). A free-slope fit is done only as a quality
# check: an error is printed when its slope is more than SLOPE_TOL from 1.
SLOPE_TOL = 0.10
MIN_STARS = 5
CLIP_SIGMA = 3.0


def slope1_zeropoint(inst_mag, cat_mag, sigma=CLIP_SIGMA):
    """Zero point with the slope of catalogue vs instrumental magnitude held at 1.

    That is just the mean of (catalogue - instrumental); here a sigma-clipped
    mean (clipping about the median, using the robust MAD scatter).

    Returns (zmag, zmag_err, zmag_std, slope, n, keep):
      zmag      sigma-clipped mean zero point
      zmag_err  uncertainty on zmag = zmag_std / sqrt(n)
      zmag_std  star-to-star scatter of the stars that survived clipping
      slope     slope of a free line fit to the same stars (quality check only)
      n         number of stars used
      keep      boolean mask of the stars used"""
    from astropy.stats import sigma_clip
    inst_mag = np.asarray(inst_mag, dtype=float)
    cat_mag = np.asarray(cat_mag, dtype=float)
    diff = cat_mag - inst_mag
    idx = np.flatnonzero(np.isfinite(diff))
    if idx.size < MIN_STARS:
        raise ValueError(f'Not enough matched stars to calculate ZMAG ({idx.size}, need {MIN_STARS})')
    clipped = sigma_clip(diff[idx], sigma=sigma, maxiters=10,
                         cenfunc='median', stdfunc='mad_std')
    keep = np.zeros(diff.shape, dtype=bool)
    keep[idx[~np.ma.getmaskarray(clipped)]] = True
    n = int(keep.sum())
    if n < MIN_STARS:
        raise ValueError(f'Not enough matched stars to calculate ZMAG ({n}, need {MIN_STARS})')
    zmag = float(np.mean(diff[keep]))
    zmag_std = float(np.std(diff[keep], ddof=1))
    zmag_err = zmag_std / np.sqrt(n)
    if np.ptp(inst_mag[keep]) > 0:
        slope = float(np.polyfit(inst_mag[keep], cat_mag[keep], 1)[0])
    else:
        slope = float('nan')
    return zmag, zmag_err, zmag_std, slope, n, keep

def band_from_header(header):
    """Turn the FITS FILTER keyword into an SDSS band letter (u, g, r, i, z).
    Accepts forms like 'g', 'G', "g'", 'gp', 'sdss_g', 'SDSS g'.
    Returns None for filters with no catalogue match (e.g. Ha, lum, grisms)."""
    raw = str(header.get('FILTER', '')).strip().lower()
    for junk in ('sdss', "'", '_', '-', ' '):
        raw = raw.replace(junk, '')
    if len(raw) == 2 and raw.endswith('p'):
        raw = raw[0]
    return raw if raw in SDSS_BANDS else None


MAST_PS1_URL = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
MAST_TIMEOUT = 90           # seconds per try; a slow MAST gives up instead of hanging
MAST_RADII = (0.15, 0.08)   # deg; cone radii tried in turn (smaller = faster for MAST)


def mast_ps1_catalog(region, width, height, mag_column, mag_lo, mag_hi):
    """Pan-STARRS1 DR2 mean PSF magnitudes from MAST (STScI), for when VizieR
    gives nothing. Asks MAST only for a small cone around the field centre (a
    fast lookup; no magnitude cut on their side), then applies the field box and
    magnitude range here. If MAST times out, tries again with a smaller cone.
    Returned with the VizieR column names (objID, RAJ2000, DEJ2000, gmag, rmag, ...)."""
    import requests
    from astropy.io import ascii
    band = mag_column[0]                      # 'gmag' -> 'g'
    psf = {b: f'{b}MeanPSFMag' for b in 'grizy'}
    columns = ['objID', 'raMean', 'decMean'] + list(dict.fromkeys([psf['g'], psf['r'], psf[band]]))
    max_radius = 0.5 * np.hypot(width, height)    # no point going beyond the box corners
    t, last_err = None, None
    for radius in MAST_RADII:
        radius = min(radius, max_radius)
        params = {'ra': region.ra.deg, 'dec': region.dec.deg, 'radius': radius,
                  'nDetections.gte': 1,
                  'columns': '[' + ','.join(columns) + ']',
                  'pagesize': 50000}
        try:
            r = requests.get(MAST_PS1_URL, params=params, timeout=(15, MAST_TIMEOUT))
            r.raise_for_status()
        except (requests.exceptions.Timeout, requests.exceptions.HTTPError,
                requests.exceptions.ConnectionError) as e:
            last_err = e
            once(f"MAST cone of {radius:.2f} deg failed ({e.__class__.__name__}); trying smaller")
            continue
        if not r.text.strip() or r.text.lstrip().startswith('<'):
            return Table()
        t = ascii.read(r.text, format='csv')
        break
    if t is None:
        raise last_err
    if len(t) == 0:
        return Table()
    # keep only the box (sky offsets from the centre, as VizieR's width/height) and the mag range
    stars = SkyCoord(np.asarray(t['raMean'], float) * u.deg, np.asarray(t['decMean'], float) * u.deg)
    dra, ddec = region.spherical_offsets_to(stars)
    mag = np.asarray(t[psf[band]], float)
    keep = ((np.abs(dra.deg) <= width / 2) & (np.abs(ddec.deg) <= height / 2)
            & (mag > mag_lo) & (mag < mag_hi))
    t = t[keep]
    out = Table()
    out['objID'] = t['objID']
    out['RAJ2000'] = np.asarray(t['raMean'], float)
    out['DEJ2000'] = np.asarray(t['decMean'], float)
    for b in dict.fromkeys(['g', 'r', band]):
        out[f'{b}mag'] = np.asarray(t[psf[b]], float)
    return out


# Forced photometry: the zero point is measured on the catalogue stars at their
# WCS positions (re-centroided), instead of detecting stars and matching them.
EDGE_BUFFER = 60           # px; catalogue stars closer than this to the edge are not used
CENTROID_BOX = 25          # px; box in which each catalogue star is re-centroided
MAX_CENTROID_SHIFT = 3.0   # px; after removing the median WCS offset, stars that move more are dropped
BLEND_FWHM = 6             # catalogue stars with another catalogue star within this many FWHM are dropped
DETECT_SIGMA = 15.0        # stars whose peak is less than this many sigma above the sky are dropped
                           # (the same 15-sigma threshold the old star detection used; fainter stars
                           # have low signal-to-noise and bias the zero point)
NEIGHBOUR_SIGMA = 5.0      # stars with any other peak this bright (sigma above sky) in their sky annulus are dropped


# Catalogue reuse: frames of the same field (same band, same image size, centre
# within CATALOG_REUSE_TOL) reuse the catalogue already fetched for that field
# instead of querying the servers again. Set CATALOG_REUSE_TOL = 0 to query
# every frame. Failed queries are not reused, so a later frame tries again.
CATALOG_REUSE_TOL = 1.0 / 60   # deg (1 arcmin)
_CATALOG_CACHE = []            # (filter, PS requested, image shape, centre SkyCoord, file, (catalog, PS))


def cached_catalog(wcs, filter, PS, fetch, image_path=None):
    """Return fetch() for this field, or the catalogue already fetched for a
    frame of the same field in this run."""
    ny, nx = wcs.array_shape
    ra, dec = wcs.all_pix2world([[nx / 2, ny / 2]], 0)[0]
    centre = SkyCoord(ra * u.deg, dec * u.deg)
    if CATALOG_REUSE_TOL > 0:
        for f, ps, shape, c, src, result in _CATALOG_CACHE:
            if f == filter and ps == PS and shape == (ny, nx):
                sep = centre.separation(c).deg
                if sep <= CATALOG_REUSE_TOL:
                    detail(f"Reusing catalogue from {os.path.basename(str(src))} "
                           f"(field centre {sep * 60:.2f}' away)")
                    return result
    result = fetch()
    catalog = result[0]
    if catalog is not None and len(catalog) > 0:
        _CATALOG_CACHE.append((filter, PS, (ny, nx), centre, image_path, result))
    return result


class SDSS_catalog:
    def __init__(self, PS = False):
        self.PS = PS
        pass

    def get_image_bounds(self, wcs):
        naxis1 = wcs.array_shape[1]
        naxis2 = wcs.array_shape[0]
        corners = [(0, 0), (0, naxis2), (naxis1, 0), (naxis1, naxis2)]
        ra, dec = wcs.all_pix2world(corners, 0).T
        
        wrapped = (ra.max() - ra.min()) > 180
        if wrapped:
            ra = np.where(ra < 180, ra + 360, ra)
        
        ra_min, ra_max = float(ra.min()), float(ra.max())
        dec_min, dec_max = float(dec.min()), float(dec.max())
        
        return ra_min, ra_max, dec_min, dec_max, wrapped

    def get_catalog(self, wcs, filter, mag_range=(12, 16), num_sources=200, mag_limit=20):
        # Get the bounds of the image in sky coordinates
        PS = self.PS
        ra_min, ra_max, dec_min, dec_max, wrapped = self.get_image_bounds(wcs)

        # Get the exposure time
        #self.header = fits.getheader(file)
        #exp_time = self.header['EXPTIME']

        # Get the magnitude range and mag limits
        #if exp_time < 60:
        #    mag_min = min(mag_range)
        #elif exp_time < 300:
        #    mag_min = min(mag_range) + 1
        #else:
        #    mag_min = min(mag_range) + 2

        mag_max = max(mag_range)
        mag_limit = mag_limit

        sdss_query = f"""
        SELECT top {num_sources} p.objID, p.ra, p.dec, p.{filter}, p.clean
        FROM PhotoObj p
        JOIN dbo.fGetObjFromRectEq({ra_min+0.03}, {dec_min+0.03}, {ra_max-0.03}, {dec_max-0.03}) r ON p.objID = r.objID
        WHERE p.clean = 1 AND p.{filter} > {mag_max - 2} AND p.{filter} < {mag_max}
        ORDER BY p.{filter} ASC
        """
        detail(sdss_query)

        job = SDSS.query_sql(sdss_query)
        # Detect HTML error response masquerading as a table
        def _is_valid_sdss(t):
            if t is None:
                return False
            expected = {'objID', 'ra', 'dec', 'clean'}
            return expected.issubset(set(t.colnames))

        if not _is_valid_sdss(job):
            once("SDSS returned invalid response (likely HTML error page)")
            job = None
        
        if self.PS:
            job = None
        # if the job is not empty but is less than 100 sources, try to get more sources iterate over this loop
        i = 0
        while job is not None and len(job) < 100 and mag_max < mag_limit:
            i  = i + 1
            mag_max = mag_max + 1
            sdss_query = f"""
            SELECT top {num_sources} p.objID, p.ra, p.dec, p.{filter}, p.clean
            FROM PhotoObj p
            JOIN dbo.fGetObjFromRectEq({ra_min+0.03}, {dec_min+0.03}, {ra_max-0.03}, {dec_max-0.03}) r ON p.objID = r.objID
            WHERE p.clean = 1 AND p.{filter} > {mag_max - (3 + i)} AND p.{filter} < {mag_max}
            ORDER BY p.{filter} ASC
            """
            detail(sdss_query)
            job = SDSS.query_sql(sdss_query)
            # Detect HTML error response masquerading as a table
            def _is_valid_sdss(t):
                if t is None:
                    return False
                expected = {'objID', 'ra', 'dec', 'clean'}
                return expected.issubset(set(t.colnames))

            if not _is_valid_sdss(job):
                once("SDSS returned invalid response (likely HTML error page)")
                job = None
            if mag_max >= mag_limit and num_sources < 1:
                print("No sources found in SDSS catalog, and mag limit reached.")
                job = None

        if job is None:
            PS = True
            # If the query fails, try querying Vizer Pan-STARRS instead
            once("SDSS query failed, trying Pan-STARRS")
            job = self.get_pan_starrs_catalog(wcs, filter, mag_range, num_sources=500)
            #print(job)

        return job, PS

    def query_ps1(self, v, region, width, height, mag_column, mag_lo, mag_hi):
        """Pan-STARRS from VizieR (CDS, then the mirrors); if that gives no stars, from MAST."""
        result = v.query_region(region, width=width*u.deg, height=height*u.deg, catalog='II/349/ps1')
        if result is not None and len(result) > 0 and len(result[0]) > 0:
            return result
        once("VizieR gave no Pan-STARRS stars, trying MAST (Pan-STARRS DR2)")
        try:
            t = mast_ps1_catalog(region, width, height, mag_column, mag_lo, mag_hi)
        except Exception as e:
            once(f"MAST Pan-STARRS query failed: {e}")
            return []
        detail(f"MAST returned {len(t)} Pan-STARRS stars")
        return [t] if len(t) else []

    def get_pan_starrs_catalog(self, wcs, filter, mag_range=(12, 16), num_sources=300, mag_limit=20):
        # Get the bounds of the image in sky coordinates
        ra_min, ra_max, dec_min, dec_max, wrapped = self.get_image_bounds(wcs)
        
        # Get the exposure time
        #self.header = fits.getheader(self.image_path)
        #exp_time = self.header['EXPTIME']

        # Get the magnitude range and mag limits
        #if exp_time < 30:
        #    mag_min = min(mag_range)
        #elif exp_time < 120:
        #    mag_min = min(mag_range) + 1
        #else:
        #    mag_min = min(mag_range) + 2

        mag_max = max(mag_range)
        mag_limit = mag_limit

        # Define the region to query with a 0.05 degree buffer
        width = (ra_max - ra_min) - 0.05
        height = (dec_max - dec_min) - 0.05
        ra_center = (ra_max + ra_min) / 2
        dec_center = (dec_max + dec_min) / 2
        region = SkyCoord(ra_center, dec_center, unit=(u.deg, u.deg), frame='icrs')
    
        # Query Pan-STARRS catalog
        mag_column = f"{filter}mag"
        v = Vizier(columns=['objID', 'RAJ2000', 'DEJ2000', mag_column, 'gmag', 'rmag'], 
                   column_filters={mag_column: f">{mag_max - 2} & <{mag_max}"}, 
                   row_limit=num_sources*100)
        result = self.query_ps1(v, region, width, height, mag_column, mag_max - 2, mag_max)

        if len(result) == 0 or len(result[0]) == 0:
            print("No sources found in Pan-STARRS catalog.")
            return None

        sorted_result = result[0].to_pandas().sort_values(by=[mag_column], ascending=True)
        top_sources = sorted_result[:num_sources]
        #turn back into astropy table
        top_result = Table.from_pandas(top_sources)
        i = 0
        # if top_result is not empty but is less than 100 sources, try to get more sources and iterate over this loop
        while top_result is not None and len(top_result) < 100 and mag_max < mag_limit:
            mag_max = mag_max + 1
            i = i + 1
            v = Vizier(columns=['objID', 'RAJ2000', 'DEJ2000', mag_column, 'gmag', 'rmag'], 
                       column_filters={mag_column: f">{mag_max - (3 + i)} & <{mag_max}"}, 
                       row_limit=num_sources*100)
            result = self.query_ps1(v, region, width, height, mag_column, mag_max - (3 + i), mag_max)
            if len(result) == 0 or len(result[0]) == 0:
                break   # keep the last non-empty list
            sorted_result = result[0].to_pandas().sort_values(by=[mag_column], ascending=True)
            top_sources = sorted_result[:num_sources]
            #turn back into astropy table
            top_result = Table.from_pandas(top_sources)

        return top_result


class ImageProcessor:
    def __init__(self, image, PS=False):
        self.image_path = image
        with fits.open(image) as hdul:
            ext = image_hdu_index(hdul)
            self.data = hdul[ext].data.astype(np.float32)
            self.header = hdul[ext].header.copy()
        self.wcs = WCS(self.header)  # Ensure consistent WCS assignment
        #if no WCS in header then print error
        if not self.wcs or not self.wcs.has_celestial:
            raise ValueError("No valid WCS in header (image not plate solved)")
        self.sdss_catalog = SDSS_catalog(PS=PS)
        self._sky_stats = None   # full-frame sigma-clipped stats, computed once (see find_sources)
        self._cat = None         # catalogue stars on this image (see catalog_positions)

    def find_sources(self):
        # The image doesn't change, so its full-frame statistics are the same
        # for every call; compute them only once (find_sources runs twice per image)
        if self._sky_stats is None:
            self._sky_stats = sigma_clipped_stats(self.data, sigma=5.0)
        mean, median, std = self._sky_stats

        try:
            fwhmval = float(str(self.header['FWHM']))
        except:
            try:
                fwhmval = (float(str(self.header['FWHMH'])) + float(str(self.header['FWHMV']))) / 2
                detail('No FWHM found, using horizontal/vertical average')
            except:
                detail('No FWHM data in header, defaulting to 8px')
                fwhmval = 8

        daofind = DAOStarFinder(fwhm=fwhmval, threshold=15 * std, exclude_border=True)
        sources = daofind(self.data)
        if sources is None or len(sources) == 0:
            raise ValueError(f"No stars detected (search FWHM {fwhmval} px)")

        for col in sources.colnames:
            sources[col].info.format = '%.8g'

        positions = np.transpose((sources['xcentroid'], sources['ycentroid']))

        min_distance = 6 * fwhmval

        # Keep a source only if no already-kept source is within min_distance
        # (in DAOStarFinder's order). A tree search gives the same result as
        # checking every pair, without slowing down in crowded fields.
        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        suppressed = np.zeros(len(positions), dtype=bool)
        keep_idx = []
        for i in range(len(positions)):
            if suppressed[i]:
                continue
            keep_idx.append(i)
            for j in tree.query_ball_point(positions[i], r=min_distance):
                if j > i:
                    suppressed[j] = True

        # Convert to numpy array for consistency
        positions = np.array([tuple(positions[i]) for i in keep_idx])

        return positions
    
        
    def _guess_fwhm(self):
        """FWHM from the header (FWHM, else the FWHMH/FWHMV average), else 8 px."""
        try:
            return float(str(self.header['FWHM']))
        except Exception:
            try:
                return (float(str(self.header['FWHMH'])) + float(str(self.header['FWHMV']))) / 2
            except Exception:
                return 8.0

    def catalog_positions(self):
        """Pixel positions of the usable catalogue stars on this image. The
        catalogue is fetched (or reused) and the stars re-centroided once per image."""
        if self._cat is None:
            self._cat = self._catalog_stars()
        return self._cat['xy']

    def _catalog_stars(self):
        """Catalogue stars to measure: WCS positions of the catalogue stars,
        re-centroided on the image. Stars near the edge, blended with another
        catalogue star, or whose centroid fails or lands more than
        MAX_CENTROID_SHIFT px from the WCS position (after removing the median
        offset, i.e. a small error in the plate solution) are dropped."""
        from astropy.wcs.wcs import NoConvergence
        from photutils.centroids import centroid_2dg
        from scipy.spatial import cKDTree

        filter = band_from_header(self.header)
        if filter is None:
            raise ValueError(f"FILTER '{self.header.get('FILTER')}' has no SDSS/Pan-STARRS band (needs u, g, r, i or z)")
        detail(f"Using catalogue band: {filter}")
        sdss_data, color, PS = self.sdss_check(filter=filter)
        if len(sdss_data) == 0:
            raise ValueError('No SDSS/Pan-STARRS sources found')
        radec = np.array([[ra, dec] for ra, dec, mag in sdss_data], dtype=float)
        mags = np.array([mag for ra, dec, mag in sdss_data], dtype=float)
        color = np.array([c for c in color], dtype=float)
        # transform from Pan-STARRS to SDSS if PS is True using Tonry et al. 2012 transformations
        if color.size > 0:
            if filter == 'g':
                mags = mags + 0.014 + 0.162*color
            elif filter == 'r':
                mags = mags - 0.001 + 0.011*color
            elif filter == 'i':
                mags = mags - 0.004 + 0.020*color
            elif filter == 'z':
                mags = mags + 0.013 - 0.050*color

        # Catalogue -> pixel positions
        try:
            xy = self.wcs.all_world2pix(radec, 0)
        except NoConvergence as e:
            good = np.ones(len(radec), dtype=bool)
            div = e.divergent
            if div is not None:
                if div.dtype == bool:
                    good = ~(np.any(div, axis=1) if div.ndim == 2 else div)
                else:
                    good[div] = False
            detail(f"catalogue positions: {len(radec)}, kept={good.sum()}")
            xy = e.best_solution[good]
            mags = mags[good]
        n_cat = len(xy)

        # On the image, away from the edges
        ny, nx = self.data.shape
        on = (np.isfinite(mags) & np.all(np.isfinite(xy), axis=1)
              & (xy[:, 0] >= EDGE_BUFFER) & (xy[:, 0] < nx - EDGE_BUFFER)
              & (xy[:, 1] >= EDGE_BUFFER) & (xy[:, 1] < ny - EDGE_BUFFER))
        xy, mags = xy[on], mags[on]
        n_on = len(xy)
        if n_on == 0:
            raise ValueError("No catalogue stars on the image")

        # Drop catalogue stars with another catalogue star nearby (both of them)
        blended = np.zeros(n_on, dtype=bool)
        if n_on > 1:
            for i, j in cKDTree(xy).query_pairs(BLEND_FWHM * self._guess_fwhm()):
                blended[i] = blended[j] = True
        xy, mags = xy[~blended], mags[~blended]

        # Re-centroid each star in a small background-subtracted box
        half = CENTROID_BOX // 2

        def centroid_at(x, y):
            xi, yi = int(round(x)), int(round(y))
            stamp = self.data[yi - half:yi + half + 1, xi - half:xi + half + 1]
            if stamp.shape != (2 * half + 1, 2 * half + 1):
                return np.nan, np.nan
            try:
                cx, cy = centroid_2dg(stamp - np.median(stamp))
            except Exception:
                return np.nan, np.nan
            if np.isfinite(cx) and np.isfinite(cy) and 0 <= cx <= 2 * half and 0 <= cy <= 2 * half:
                return xi - half + cx, yi - half + cy
            return np.nan, np.nan

        # First the 30 brightest stars, to measure any small offset in the plate
        # solution; then every star, starting from the offset-corrected position
        bright = np.argsort(mags)[:30]
        cb = np.array([centroid_at(*xy[k]) for k in bright]).reshape(-1, 2)
        okb = np.all(np.isfinite(cb), axis=1)
        offset0 = np.median(cb[okb] - xy[bright][okb], axis=0) if okb.sum() >= 3 else np.zeros(2)

        # Too faint: peak less than DETECT_SIGMA above the sky (as the old detection
        # threshold). Checked before centroiding, so faint stars cost nothing.
        _, sky, sky_std = sigma_clipped_stats(self.data[::4, ::4], sigma=5.0)
        bright_enough = np.zeros(len(xy), dtype=bool)
        for k, p in enumerate(xy + offset0):
            xi, yi = int(round(p[0])), int(round(p[1]))
            bright_enough[k] = self.data[yi - 3:yi + 4, xi - 3:xi + 4].max() - sky >= DETECT_SIGMA * sky_std
        n_faint = int((~bright_enough).sum())

        cxy = np.full(xy.shape, np.nan)
        for k in np.flatnonzero(bright_enough):
            cxy[k] = centroid_at(*(xy[k] + offset0))
        ok = np.all(np.isfinite(cxy), axis=1)
        if ok.sum() < MIN_STARS:
            raise ValueError(f'Not enough catalogue stars could be centred ({ok.sum()}, need {MIN_STARS})')
        offset = np.median(cxy[ok] - xy[ok], axis=0)      # small plate-solution error
        resid = np.full(len(xy), np.inf)
        resid[ok] = np.hypot(*(cxy[ok] - xy[ok] - offset).T)
        good = resid <= MAX_CENTROID_SHIFT

        # Drop stars with any other star (of any brightness, catalogued or not)
        # in their sky annulus: its light biases the sky high and the star faint.
        # A quick peak search finds them (much faster than full star detection).
        from photutils.detection import find_peaks
        peaks = find_peaks(self.data, threshold=sky + NEIGHBOUR_SIGMA * sky_std, box_size=5)
        n_crowded = 0
        if peaks is not None and len(peaks) > 0:
            fwhm0 = self._guess_fwhm()
            r_out = 2.5 * fwhm0 + 18          # outer radius of the sky annulus in ap_phot_mags
            r_self = max(3.0, fwhm0)          # peaks this close are the star itself
            ptree = cKDTree(np.column_stack((peaks['x_peak'], peaks['y_peak'])))
            for k in np.flatnonzero(good):
                d = np.hypot(*(ptree.data[ptree.query_ball_point(cxy[k], r_out)] - cxy[k]).T)
                if np.any(d > r_self):
                    good[k] = False
                    n_crowded += 1
        detail(f"Catalogue stars: {n_cat} in catalogue, {n_on} on the image, {blended.sum()} blended, "
               f"{n_faint} too faint, {n_crowded} with a neighbour in the sky annulus, {good.sum()} used "
               f"(WCS offset {offset[0]:+.2f}, {offset[1]:+.2f} px)")
        if good.sum() < MIN_STARS:
            raise ValueError(f'Not enough catalogue stars could be centred ({good.sum()}, need {MIN_STARS})')
        return {'xy': cxy[good], 'mag': mags[good]}

    def compute_fwhm_pixel_method(self, positions, size=30, write_header=False):
        from astropy.nddata import Cutout2D
        from astropy.stats import SigmaClip
        from photutils.background import Background2D, MedianBackground

        fwhm_list = []

        bkg_estimator = MedianBackground()
        sigma_clip = SigmaClip(sigma=3.0)
        bkg = Background2D(self.data, (100, 100), filter_size=(5, 5),
                           sigma_clip=sigma_clip, bkg_estimator=bkg_estimator)

        data = self.data.astype(float)
        data -= bkg.background

        from scipy import ndimage

        for x, y in positions:
            x, y = int(round(x)), int(round(y))
            if (x - size < 0 or x + size >= data.shape[1] or
                    y - size < 0 or y + size >= data.shape[0]):
                continue

            cutout = data[y - size:y + size + 1, x - size:x + size + 1]
            # Peak of THIS star (centre of the cutout), not a brighter neighbour
            peak = cutout[size - 1:size + 2, size - 1:size + 2].max()
            if peak <= 0:
                continue
            # Pixels above half maximum that are connected to the star's centre
            labels, _ = ndimage.label(cutout >= 0.5 * peak)
            star = labels[size, size]
            if star == 0:
                continue
            area = np.count_nonzero(labels == star)
            # A round star's half-max region is a disc of diameter FWHM
            fwhm_list.append(2.0 * np.sqrt(area / np.pi))

        if not fwhm_list:
            raise ValueError("Could not measure FWHM (no usable stars away from the edges)")
        fwhm_median = round(float(np.median(fwhm_list)), 2)
        # Keep the FWHM in memory for this run's photometry
        self.header['FWHM'] = fwhm_median
        # Only change the file itself when a write flag was given
        if write_header:
            update_image_header(self.image_path, {'FWHM': fwhm_median})

        return fwhm_list, fwhm_median

    def sdss_check(self, filter=None):
        if filter is None:
            filter = band_from_header(self.header)
        catalog, PS = cached_catalog(self.wcs, filter, self.sdss_catalog.PS,
                                     lambda: self.sdss_catalog.get_catalog(self.wcs, filter=filter),
                                     image_path=self.image_path)
        if catalog is None or len(catalog) == 0:
            raise ValueError("No catalogue stars found in SDSS or Pan-STARRS for this field")
        sdss_sources = []
        color = []

        detail(catalog.colnames)
        for row in catalog:
            try:
                ra, dec, mag, clean = row['ra'], row['dec'], row[filter], row['clean']
                if clean == 1:
                    sdss_sources.append((ra, dec, mag))
            except:
                mag_column = f"{filter}mag"
                ra, dec, mag, gmag, rmag = row['RAJ2000'], row['DEJ2000'], row[mag_column], row['gmag'], row['rmag']
                sdss_sources.append((ra, dec, mag))
                color.append(gmag - rmag)
        
        return sdss_sources, color, PS

    def ap_phot_mags(self, pixel_positions):

        #Calculate background value for the whole image
        #img_bkg_mean, img_bkg_median, img_bkg_std = sigma_clipped_stats(self.data, sigma=3.0)

        FWHM = float(str(self.header['FWHM']))

        radius = FWHM * 2.5
        width = 8
        buffer = 10

        apertures = CircularAperture(pixel_positions, r=radius)
        sky_annulus = CircularAnnulus(pixel_positions, r_in=radius + buffer, r_out=radius + buffer + width)

        phot_table = aperture_photometry(self.data, apertures, method='exact', wcs=self.wcs)
        
        # Initialize saturation mask for sources
        saturated_sources = []

        # Build each star's masks once (building them inside the loop redid
        # every star's mask for every star, which got slow in rich fields)
        ap_masks = apertures.to_mask(method='center')
        sky_masks = sky_annulus.to_mask(method='center')

        # Check for pixel-level saturation
        for i, _ in enumerate(pixel_positions):
            aperture_mask = ap_masks[i]  # Get mask for the aperture
            aperture_data = aperture_mask.multiply(self.data)  # Extract aperture pixels
            aperture_pixels = aperture_data[aperture_mask.data > 0]  # Only valid pixels within the mask

            # Check if any pixel exceeds 60,000
            if np.any(aperture_pixels > 60000):
                saturated_sources.append(i)

        # Convert to numpy array for easier indexing
        aperture_sum = np.array(phot_table['aperture_sum'], dtype=np.float64)

        # Set aperture sums of saturated sources to NaN
        aperture_sum[saturated_sources] = np.nan
        phot_table['aperture_sum'] = aperture_sum  # Update the photometry table 
        
        bkgmean = []

        for i in range(len(pixel_positions)):
            sky_mask = sky_masks[i]
            sky_data = sky_mask.multiply(self.data)
            sky_data_1d = sky_data[sky_mask.data > 0]
            mean, _, _ = sigma_clipped_stats(sky_data_1d, sigma=3.0)
            bkgmean.append(mean)

        # egain = self.header['EGAIN',0.25]
        # gain = 4*egain
        gain = 1.76   # e-/ADU, the same as photstars (GAIN), so ZMAG is per electron

        bkgmean = np.array(bkgmean)
        ap_flux = gain*phot_table['aperture_sum'] - (gain*bkgmean * apertures.area)
        exp = self.header['EXPTIME']
        ap_mag = -2.5 * np.log10(ap_flux / exp)

        return ap_mag
    

    def zmag_calc(self):
        # Forced photometry on the catalogue stars (see _catalog_stars)
        cat = self._cat if self._cat is not None else self._catalog_stars()
        self._cat = cat
        star_positions = cat['xy']
        sdss_positions = star_positions
        sdss_mags = cat['mag']

        ap_mag = self.ap_phot_mags(star_positions)
        ap_mag = np.array(ap_mag)

        zmaglist = sdss_mags - ap_mag
        ap_maglist = ap_mag
        sdss_maglist = sdss_mags

        # Zero point with the slope held at 1: sigma-clipped mean of
        # (catalogue - instrumental). NaNs (saturated / negative flux) are dropped.
        zmag, zmag_err, zmag_std, slope, n_stars, keep = slope1_zeropoint(ap_mag, sdss_mags)
        ap_maglist = ap_mag[keep]
        sdss_maglist = sdss_mags[keep]
        zmaglist = sdss_maglist - ap_maglist
        detail(f"Stars used: {n_stars} of {len(ap_mag)} matched "
               f"({CLIP_SIGMA:g}-sigma clipped)")

        # Free-slope fit: quality check only, never used for the zero point
        if not np.isfinite(slope):
            print("Warning: could not fit a slope (all stars have the same instrumental magnitude)")
        elif abs(slope - 1) > SLOPE_TOL:
            print(f"ERROR: free-fit slope {slope:.3f} is more than {SLOPE_TOL:.0%} from 1; "
                  f"the photometry is suspect (sky subtraction, saturation, mismatched stars?) "
                  f"and ZMAG {zmag:.3f} should not be trusted")
        else:
            detail(f"Free-fit slope {slope:.3f} (quality check only; ZMAG uses slope = 1)")

        if args.plot:
            xs = np.array([ap_maglist.min(), ap_maglist.max()])
            plt.scatter(ap_maglist, sdss_maglist)
            plt.plot(xs, xs + zmag, label=f'slope = 1, ZMAG = {zmag:.3f}')
            if np.isfinite(slope):
                icpt = np.mean(sdss_maglist) - slope * np.mean(ap_maglist)
                plt.plot(xs, slope * xs + icpt, ls='--', label=f'free fit, slope = {slope:.3f}')
            plt.xlabel('Instrumental Magnitude')
            plt.ylabel('SDSS Magnitude')
            plt.title('SDSS vs. Instrumental Magnitudes')
            plt.legend()
            plt.show()

        if args.plotZP:
            plt.scatter(sdss_maglist, zmaglist)
            plt.axhline(zmag, label=f'ZMAG = {zmag:.3f}')
            plt.axhline(zmag + zmag_std, ls=':')
            plt.axhline(zmag - zmag_std, ls=':')
            plt.xlabel('SDSS Magnitude')
            plt.ylabel('ZMAG')
            plt.title('ZMAG vs. SDSS')
            plt.legend()
            plt.show()

        return (round(zmag, 3), round(zmag_err, 4), round(zmag_std, 3),
                slope, n_stars, sdss_positions)

    def plot_stars(self, pixel_positions):
        FWHM = float(str(self.header['FWHM']))
        apertures = CircularAperture(pixel_positions, r=FWHM * 2.5)
        #sdss_data, color = self.sdss_check()
        #sdss_positions = np.array([[ra, dec] for ra, dec, mag in sdss_data])
        #sdss_positions = self.wcs.all_world2pix(sdss_positions, 0)
        #sdss_apertures = CircularAperture(sdss_positions, r=10)
        plt.figure()
        vmin = np.percentile(self.data, 5)
        vmax = np.percentile(self.data, 95)
        plt.imshow(self.data, cmap='Greys', origin='lower', vmin=vmin, vmax=vmax)
        apertures.plot(color='magenta', lw=0.5, alpha=0.5)
        #sdss_apertures.plot(color='magenta', lw=1.5, alpha=0.5)
        plt.title('Matched Sources (Magenta)')
        plt.show()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run ZMagCalc on a FITS image.")
    parser.add_argument("path", type=str, help="Path to the FITS image files to process.")
    parser.add_argument("--plot", action="store_true", help="Plot instrumental vs. SDSS magnitudes with the slope = 1 line and the free fit.")
    parser.add_argument("--show", action="store_true", help="Display plots of detected sources.")
    parser.add_argument("--write", action="store_true", help="Write the ZMAG (slope held at 1, sigma-clipped mean) to the FITS header.")
    parser.add_argument("--plotZP", action="store_true", help="Plot the SDSS magnitude vs the ZMAG.")
    parser.add_argument("--PS1", action="store_true", default=False, help="Use Pan-STARRS instead of SDSS.")
    parser.add_argument("--rewrite", action="store_true", help="Recalculate and overwrite an existing ZMAG in the FITS header.")
    parser.add_argument("--writeAVG", action="store_true", help="Same as --write (kept so old commands still work).")
    parser.add_argument("--rewriteAVG", action="store_true", help="Same as --rewrite (kept so old commands still work).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print every step (default: results and warnings; "
                        "everything is in calczp_log.txt next to the images either way).")
    args = parser.parse_args()
    # Files are only modified when one of these flags is given
    write_any = args.write or args.writeAVG or args.rewrite or args.rewriteAVG

    target = os.path.expanduser(args.path)
    if os.path.isdir(target):
        files = [os.path.join(target, f) for f in os.listdir(target)
                 if f.lower().endswith(FITS_EXTENSIONS)]
    elif os.path.isfile(target):
        files = [target]
    else:
        # allow a wildcard pattern, e.g. "night/*_g_*.fts.fz"
        files = [f for f in glob.glob(target) if f.lower().endswith(FITS_EXTENSIONS)]
        if not files:
            print(f"No such file or folder: {args.path}")
            raise SystemExit(1)

    files = sorted(set(files))
    import shlex, sys
    quietlog.start('calczp', args.verbose, shlex.join(['calczp'] + sys.argv[1:]))
    if files:
        quietlog.log_to(os.path.join(os.path.dirname(os.path.abspath(files[0])), 'calczp_log.txt'))
    print(f"Found {len(files)} file(s)")

    rewriting = args.rewrite or args.rewriteAVG
    done, skipped = [], []

    for file in files:
        # Without --rewrite/--rewriteAVG, leave images that already have a ZMAG alone
        if not rewriting and 'ZMAG' in read_image_header(file):
            detail(f"File {file} already has ZMAG in the header.")
            skipped.append((file, 'already has ZMAG'))
            continue

        detail(f"Calculating ZMAG for {file}")
        try:
            processor = ImageProcessor(file, PS=args.PS1)
            processor.compute_fwhm_pixel_method(processor.catalog_positions(), write_header=write_any)
            zmag, zmag_err, zmag_std, slope, n_stars, stars = processor.zmag_calc()
        except Exception as e:
            print(f"Skipping {file}: {e}")
            if rewriting:
                # Don't leave a stale ZMAG behind when a rewrite fails
                update_image_header(file, remove=('ZMAG', 'ZMAGERR', 'ZMAGSTD', 'ZMAGN'))
            skipped.append((file, str(e)))
            continue

        if args.show:
            processor.plot_stars(stars)

        # Every write flag stores the same slope = 1 zero point
        if write_any:
            update_image_header(file, {
                'ZMAG': (zmag, 'Zero point, slope=1, sigma-clipped mean'),
                'ZMAGERR': (zmag_err, 'Error on ZMAG = ZMAGSTD/sqrt(ZMAGN)'),
                'ZMAGSTD': (zmag_std, 'Star-to-star scatter in ZMAG'),
                'ZMAGN': (n_stars, 'Number of stars used for ZMAG'),
            })

        print(f"{os.path.basename(file)}  ZMAG: {zmag} ± {zmag_err}   (ZMAGSTD: {zmag_std}, {n_stars} stars)")
        done.append((file, zmag if write_any else None))

    print("\n===== Summary =====")
    print(f"Done: {len(done)}   Skipped: {len(skipped)}")
    for file, value in done:
        detail(f"  OK    {os.path.basename(file)}" + (f"  ZMAG written: {value}" if value is not None else ""))
    have = sum(why == 'already has ZMAG' for _, why in skipped)
    if have:
        print(f"  {have} already had a ZMAG and were left alone (--rewrite replaces them)")
    for file, why in skipped:
        (detail if why == 'already has ZMAG' else print)(f"  SKIP  {os.path.basename(file)}  ({why})")
    if quietlog.path():
        print(f"Full log: {quietlog.path()}")
