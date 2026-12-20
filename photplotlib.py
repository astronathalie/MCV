from astropy.stats import sigma_clipped_stats
from astropy.io import fits
from photutils.aperture import ApertureStats, CircularAperture, CircularAnnulus, aperture_photometry, EllipticalAperture, EllipticalAnnulus
from photutils.centroids import centroid_sources, centroid_2dg
import matplotlib.pyplot as plt
import numpy as np
from astropy.stats import SigmaClip
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs import WCS
import pandas as pd
import os
import re
import shutil
import tempfile
import weakref
import shlex
import glob
from astropy.time import Time
from photutils.profiles import RadialProfile
import subprocess
import warnings
from quietlog import detail, once  # detail: log only (screen with --verbose); once: repeats go to the log
import mirror_fallback  # noqa: F401  (SIMBAD/VizieR: CDS, then Harvard, then South Africa)
from astroquery.vizier import Vizier
warnings.filterwarnings('ignore')
from astropy.visualization import ZScaleInterval, ImageNormalize

from pathlib import Path
from datetime import date

from mpl_toolkits.axes_grid1 import make_axes_locatable
from astropy import coordinates as coord
import configparser
import array
from astroquery.jplhorizons import Horizons
from astroquery.simbad import Simbad
from datetime import datetime

# Observatory location for JPL Horizons (moving targets). Horizons wants degrees
# (east positive) and the elevation in KILOMETRES.
WINER_LOC = {'lon': -110 - 36/60 - 6.42/3600, 'lat': 31 + 39/60 + 56.08/3600, 'elevation': 1.5157}


###################################
### Photometry Performing Class ###
###################################

class PhotometryPipeline:
    """
    Encapsulates relative photometry steps: performing photometry,
    calculating aperture-scale ratios, and finding magnitudes.
    """
    def __init__(self,
                 file_dir: str,
                 star_list_pix: list,
                 ref_image: str = None,
                 target_name: str = None,
                 aperture_radius: float = 8,
                 annulus_inner: float = 15,
                 annulus_outer: float = 25,
                 aperture_fwhm: float = 1.25,
                 aperture_min: float = 4,
                 afactor: float = 1.0,
                 bfactor: float = 1.0,
                 gap: float = 5.0,
                 theta: float = 0,
                 gain: float = None,
                 rdnoise: float = 2.8,
                 non_sid_id: str = None,
                 non_sid_loc=None,
                 comp_combine: str = 'robust',
                 comp_rms_cut: float = 3.0,
                 comp_frame_clip: float = 5.0,
                 comp_var_limit: float = 0.01,
                 recenter: bool = True,
                 fixed_aperture: int = None):
        self.file_dir = file_dir
        self.star_list_pix = star_list_pix
        self.ref_image = ref_image
        self.target_name = target_name
        self.ap_radius = aperture_radius     # fixed aperture (perform_phot; fallback if the FWHM can't be measured)
        self.ap_fwhm = aperture_fwhm         # perform_var_fwhm_phot: aperture = aperture_fwhm x FWHM ...
        self.ap_min = aperture_min           # ... but at least aperture_min px
        if fixed_aperture is not None and (fixed_aperture != int(fixed_aperture) or fixed_aperture < 1):
            raise ValueError(f'The fixed aperture radius must be a whole number of pixels, 1 or more '
                             f'(got {fixed_aperture})')
        self.fixed_aperture = fixed_aperture  # perform_var_fwhm_phot: this radius (px) on every frame,
                                              # instead of following the FWHM (None: follow the FWHM)
        self.an_inner = annulus_inner
        self.an_outer = annulus_outer
        self.a = afactor
        self.b = bfactor
        self.gap = gap
        self.theta = theta
        self.gain = gain
        self.rdnoise = rdnoise
        # Moving (non-sidereal) targets: the object's JPL Horizons name/number, and the
        # observatory (default Winer). Used when a photometry function gets non_sidereal=True.
        self.non_sid_id = non_sid_id
        self.non_sid_loc = non_sid_loc
        # How the comparison stars are combined (see _ensemble):
        #   'robust'   = the plain sum, but dropping a star
        #                that is comp_rms_cut x noisier than the others all night, and leaving a
        #                star out of single frames where it jumps by more than comp_frame_clip sigma
        #   'sum'      = the old plain sum of the comparison-star fluxes
        self.comp_combine = comp_combine
        self.comp_rms_cut = comp_rms_cut
        self.comp_frame_clip = comp_frame_clip
        self.recenter = recenter               # False: measure each star exactly where its frame's WCS
                                               # puts it (forced photometry), no centroiding
        self.comp_var_limit = comp_var_limit   # slow variation (time-binned rms, fraction) above which a
                                               # star is dropped (if it's an outlier) or warned about
        '''The above parameters are default values and can be changed if needed
        The value are set when you run it.
        The gain and rdnoise are set to correct values (MAY 2025 RLMT) but can be changed if needed
        GAIN will read from the header if set to None, this is currently set to use 4*egain due to binning
        '''
        # Decompressed copies of .fz images, kept on disk for the life of this pipeline (see _get_data)
        self._cache_dir = None
        self._cache = {}

    def _get_data(self, fname):
        """Image pixels, as fits.getdata(fname).

        Compressed (.fz) images are slow to decompress and every image is read
        several times per run (perform_var_fwhm_phot, calc_ap_ratio's two passes,
        find_mags). So the first read of a .fz image saves the decompressed pixels
        as a .npy file in a temporary folder, and later reads load that instead.
        The folder is deleted when this pipeline object is deleted (or replaced,
        or the kernel restarts) or when you call clear_cache(). Plain FITS files
        are read directly. Budget ~4 bytes x pixels of temporary disk per .fz image
        (~64 MB for 4096x4096)."""
        if not str(fname).lower().endswith('.fz'):
            return fits.getdata(fname)
        key = os.path.abspath(fname)
        cached = self._cache.get(key)
        if cached is not None and os.path.exists(cached):
            return np.load(cached, mmap_mode='r')
        data = fits.getdata(fname)
        if self._cache_dir is None:
            self._cache_dir = tempfile.mkdtemp(prefix='photstars_cache_')
            weakref.finalize(self, shutil.rmtree, self._cache_dir, ignore_errors=True)
            detail(f'Keeping decompressed copies of .fz images in {self._cache_dir} '
                   f'(deleted when this pipeline is deleted, or call pipe.clear_cache())')
        path = os.path.join(self._cache_dir, f'{len(self._cache):06d}.npy')
        np.save(path, data)
        self._cache[key] = path
        return data

    def clear_cache(self):
        """Delete the temporary decompressed copies of .fz images."""
        if self._cache_dir is not None:
            shutil.rmtree(self._cache_dir, ignore_errors=True)
        self._cache_dir = None
        self._cache = {}

    def _load_images(self, filt):
        path = self.file_dir + '/'
        patterns = ['*.fts', '*.fts.fz', '*.fit', '*.fits']
        files = []
        for p in patterns:
            files += glob.glob(os.path.join(path, '*_' + filt + '_') + p)
        return sorted(files)

    def _read_header(self, fname):
        try:
            hdr = fits.getheader(fname, ext=1)
        except Exception:
            hdr = fits.getheader(fname, ext=0)
        if self.gain is None:
            egain = hdr.get('EGAIN', 1)
            self.gain = 4 * egain
        return hdr

    def _mid_time(self, hdr):
        """Mid-exposure time as an astropy Time (UTC).
        pyscope (RLMT/MACRO) headers: UT = true exposure start; DATE-OBS, JD, MJD, TELUT
        are written after readout (~EXPTIME + ~1 s after start), despite the DATE-OBS comment.
        The filename/BLKSTRT is the *scheduled* block start and is not used."""
        exptime = float(hdr['EXPTIME'])
        if 'UT' in hdr:
            start = Time(hdr['UT'], scale='utc')
        else:
            # fallback: back out exposure + ~1.1 s readout from the end-of-readout stamp
            start = Time(hdr['DATE-OBS'], scale='utc') - (exptime + 1.1) * u.s
        return start + (exptime / 2) * u.s

    def _bjd_tdb(self, hdr, target_coord):
        """BJD_TDB at mid-exposure for target_coord (SkyCoord), using the site in the header."""
        t = self._mid_time(hdr)
        if 'TELLAT' in hdr and 'TELLONG' in hdr:
            site = coord.EarthLocation(lat=float(hdr['TELLAT']) * u.deg, lon=float(hdr['TELLONG']) * u.deg)
        else:  # RLMT, Winer Observatory
            site = coord.EarthLocation(lat=31.6656 * u.deg, lon=-110.6019 * u.deg, height=1515 * u.m)
        t = Time(t, location=site)
        return (t.tdb + t.light_travel_time(target_coord, 'barycentric')).jd

    ###                                   ###
    ### Photometry: one core for all modes ###
    ###                                   ###
    # perform_phot, perform_var_fwhm_phot and find_mags all run _photometry;
    # they differ only in where the apertures come from and in these settings.
    _MODES = {
        # relative photometry with fixed apertures (or the frame table's, use_hdr_ap)
        'phot': dict(results='_Results_', recenter_msg='Background is too high, recentering',
                     drop_bad_frames=True, magnitudes=False, can_plot=True, returns_table=True,
                     big_display=False),
        # relative photometry with apertures from each frame's FWHM (recorded in the frame table)
        'var_fwhm': dict(results='Results_', recenter_msg='Backround is higher than the star, recentering',
                         drop_bad_frames=True, magnitudes=False, can_plot=True, returns_table=True,
                         big_display=True),
        # calibrated magnitudes (SCALE from the frame table, ZMAG from the header)
        'mags': dict(results='Results_Cal_', recenter_msg='Backround too high, recentroiding',
                     drop_bad_frames=True, magnitudes=True, can_plot=False, returns_table=False,
                     big_display=False),
    }

    @staticmethod
    def _skip_reason(saturated_stars, negative_star):
        """'a saturated pixel on star 3 and a negative source sum on star 0 (the target)'"""
        name = lambda k: f'star {k} (the target)' if k == 0 else f'star {k}'
        reasons = []
        if saturated_stars:
            reasons.append('a saturated pixel on ' + ', '.join(name(k) for k in saturated_stars))
        if negative_star is not None:
            reasons.append('a negative source sum on ' + name(negative_star))
        return ' and '.join(reasons)

    def _horizons_location(self):
        """Observer location for Horizons: non_sid_loc (an MPC code like '648', or a
        dict of lon/lat in degrees and elevation in km), default Winer."""
        loc = self.non_sid_loc if self.non_sid_loc is not None else WINER_LOC
        if isinstance(loc, dict) and float(loc.get('elevation', 0)) > 10:
            loc = dict(loc, elevation=float(loc['elevation']) / 1000)
            print(f"non_sid_loc elevation looks like metres; using {loc['elevation']:.4f} km for Horizons")
        return loc

    def _horizons_radec(self, jds):
        """{jd: (ra, dec)} of the moving target at each UTC JD, from JPL Horizons
        (one query per 50 epochs instead of one per frame)."""
        if not self.non_sid_id:
            raise ValueError("non_sidereal=True needs the object's JPL Horizons name or number: "
                             "PhotometryPipeline(..., non_sid_id='433')")
        loc = self._horizons_location()
        jds = sorted(set(jds))
        out = {}
        for k in range(0, len(jds), 50):
            chunk = jds[k:k + 50]
            eph = Horizons(id=self.non_sid_id, location=loc, epochs=chunk).ephemerides()
            for jd, ra, dec in zip(eph['datetime_jd'], eph['RA'], eph['DEC']):
                out[float(jd)] = (float(ra), float(dec))
        # Horizons may round the epochs: match each requested JD to the nearest one returned
        got = np.array(sorted(out))
        return {jd: out[float(got[np.argmin(np.abs(got - jd))])] for jd in jds}

    def _target_radec(self, target_name):
        """Target RA, Dec (deg). If self.target_radec is set (photstars_auto sets it to the
        position it already looked up), that; otherwise SIMBAD, moved to today with its
        proper motion, asked once per target and remembered for the rest of the run."""
        preset = getattr(self, 'target_radec', None)
        if preset is not None:
            return preset
        cache = self.__dict__.setdefault('_target_cache', {})
        if target_name in cache:
            return cache[target_name]
        result = mirror_fallback.simbad_object(target_name)
        if result is None:
            raise ValueError(f"couldn't find '{target_name}' by name (SIMBAD and other catalogues)")
        target = SkyCoord(
            ra=result['ra'][0],
            dec=result['dec'][0],
            unit=(u.deg, u.deg),
            pm_ra_cosdec=result['pmra'][0]*u.mas/u.yr,
            pm_dec=result['pmdec'][0]*u.mas/u.yr,
            obstime=Time('J2000.0'),
            frame='icrs'
        )
        target = target.apply_space_motion(new_obstime=Time(datetime.now().isoformat()))
        ra = target.ra.deg
        dec = target.dec.deg
        detail('Target RA:', ra)
        detail('Target Dec:', dec)
        cache[target_name] = (ra, dec)
        return ra, dec

    def _var_fwhm_apertures(self, im, xy, data, title):
        """Aperture and annulus radii from the frame's median FWHM:
          aperture = aperture_fwhm x FWHM, but at least aperture_min px
          annulus  = at least annulus_inner-annulus_outer px, inner edge at least 3 x FWHM
        If the FWHM can't be measured, the fixed aperture_radius is used.
        With fixed_aperture set, the aperture is that many px on every frame; the FWHM is
        still measured, for the annulus and for calc_ap_ratio's larger aperture.
        Rounded to whole pixels and recorded (with the FWHM) in the frame table
        (<title>FrameInfo.csv); the image itself is not touched."""
        fwhm = self.find_fwhm(im, positions = xy, size = 30, data = data)
        medianfwhm = np.median(fwhm) if len(fwhm) else np.nan

        if np.isfinite(medianfwhm):
            aperture_radius = max(self.ap_min, self.ap_fwhm * medianfwhm)  # Radius of the aperture
            annulus_inner_radius = max(self.an_inner, (medianfwhm*3))      # Inner radius of the annulus
        else:
            once(f"FWHM could not be measured on {im}; using the fixed aperture of "
                 f"{getattr(self, 'fixed_aperture', None) or self.ap_radius} px")
            aperture_radius = self.ap_radius
            annulus_inner_radius = self.an_inner
        if getattr(self, 'fixed_aperture', None) is not None:
            aperture_radius = self.fixed_aperture
            annulus_inner_radius = max(annulus_inner_radius, aperture_radius + 3)  # sky stays outside it
        annulus_outer_radius = max(self.an_outer, annulus_inner_radius+5)  # Outer radius of the annulus
        aperture_radius = int(round(aperture_radius))
        annulus_inner_radius = int(round(annulus_inner_radius))
        annulus_outer_radius = int(round(annulus_outer_radius))

        if aperture_radius > 20:
            once(f"Warning: Aperture radius {aperture_radius} is larger than 20 pixels. Check the image {im}.")

        # Record the aperture and annulus (and the FWHM they came from) in the frame table
        self._set_frame_info(title, im, AP_R=aperture_radius, AN_R1=annulus_inner_radius,
                             AN_R2=annulus_outer_radius,
                             AP_FWHM=round(float(medianfwhm), 2) if np.isfinite(medianfwhm) else np.nan)
        return aperture_radius, annulus_inner_radius, annulus_outer_radius

    # ---------------------------------------------------------------------------
    # Frame table: per-frame values the pipeline works out (apertures, FWHM, the
    # aperture-correction SCALE) are kept in <file_dir>/<title>FrameInfo.csv, one
    # row per image, instead of being written into the science images' headers.
    # Frames processed by older versions (values in the header only) still work:
    # if a frame isn't in the table, the header is used.
    # ---------------------------------------------------------------------------
    _FRAME_COLS = ['file', 'AP_R', 'AN_R1', 'AN_R2', 'AP_FWHM', 'SCALE', 'SC_ERR']

    def _frame_table_path(self, title):
        return os.path.join(self.file_dir, f"{title or ''}FrameInfo.csv")

    def _frame_table(self, title):
        """{image file name: {column: value}} for this title, loaded from disk once."""
        tables = self.__dict__.setdefault('_frame_tables', {})
        if title not in tables:
            rows = {}
            path = self._frame_table_path(title)
            if os.path.exists(path):
                for r in pd.read_csv(path).to_dict('records'):
                    rows[r['file']] = {k: v for k, v in r.items() if k != 'file'}
            tables[title] = rows
        return tables[title]

    def _set_frame_info(self, title, im, **values):
        self._frame_table(title).setdefault(os.path.basename(im), {}).update(values)

    def _save_frame_table(self, title):
        rows = [{'file': f, **v} for f, v in sorted(self._frame_table(title).items())]
        df = pd.DataFrame(rows)
        df = df.reindex(columns=self._FRAME_COLS + [c for c in df.columns if c not in self._FRAME_COLS])
        df.to_csv(self._frame_table_path(title), index=False)

    def _frame_value(self, title, im, hdr, key, default=None):
        """A per-frame value: the frame table first, then (older runs) the header."""
        v = self._frame_table(title).get(os.path.basename(im), {}).get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            return v
        if hdr is not None and key in hdr:
            return hdr[key]
        if default is not None:
            return default
        raise KeyError(f"{key} not found for {os.path.basename(im)} (frame table or header)")

    def _large_apertures(self, fwhm, ap_r, an_i, an_o, large_fwhm):
        """The big aperture for calc_ap_ratio: large_fwhm x FWHM (default 4, never less than 3),
        with its own sky ring starting 3 px outside it so star light and sky don't overlap.
        The FWHM comes from the frame table (AP_FWHM, from perform_var_fwhm_phot); for frames
        without it, it's estimated from the aperture (AP_R / aperture_fwhm)."""
        k = 4.0 if large_fwhm is True else max(3.0, float(large_fwhm))
        if fwhm is None or not np.isfinite(fwhm):
            fwhm = ap_r / self.ap_fwhm
        big_r = int(round(max(k * fwhm, ap_r)))
        big_an_i = big_r + 3
        big_an_o = big_an_i + max(10, int(an_o - an_i))
        return big_r, big_an_i, big_an_o

    def _measure_star(self, data, hdr, im, i, x, y, ap_r, an_i, an_o, sigclip, recenter_msg):
        """Re-centroid one star (unless self.recenter is False) and measure it. Returns
        (x, y, source_sum, error, bkg_sum, saturated, negative); on a negative flux (comparison
        stars only; a negative target is measured like any other) the measurements are None."""
        ap = CircularAperture((x, y), r=ap_r)
        an = CircularAnnulus((x, y), r_in=an_i, r_out=an_o)
        # Begin Saturation Check
        mask = ap.to_mask(method='center')
        cutout = mask.cutout(data)
        ap_pixels = cutout[mask.data.astype(bool)]
        # Check for saturation
        saturated = False
        if np.any(ap_pixels > 60000):
            detail(f"Saturated pixel found in {im}!")
            saturated = True
        bkg_stats = ApertureStats(data, an, sigma_clip=sigclip)
        ap_stats = ApertureStats(data, ap)

        # Recentroid the aperture
        if bkg_stats.median > ap_stats.mean:
            detail(recenter_msg)
            an = CircularAnnulus((x, y), r_in=an_i + 10, r_out=an_o + 10)
            bkg_stats = ApertureStats(data, an, sigma_clip=sigclip)
        x0, y0 = x, y
        try:
            if not getattr(self, 'recenter', True):
                raise StopIteration      # forced photometry: keep the WCS position
            # Background-subtract only a cutout around the star (it just has to hold the
            # 25x25 centroid box) instead of the whole frame; same centroid, much faster
            cx0 = max(int(round(float(x))) - 30, 0)
            cy0 = max(int(round(float(y))) - 30, 0)
            sub = data[cy0:cy0 + 61, cx0:cx0 + 61] - bkg_stats.median
            xc, yc = centroid_sources(sub, float(x) - cx0, float(y) - cy0, box_size=(25,25), centroid_func=centroid_2dg)
            x, y = float(np.ravel(xc)[0]) + cx0, float(np.ravel(yc)[0]) + cy0
            if np.isnan(x) or np.isnan(y):
                raise ValueError
        except StopIteration:
            x, y = x0, y0
        except Exception:
            detail(f"  → centroid failed for star {i} on image {im}, trying again")
            x, y = x0, y0
            ap_stats = ApertureStats(data, ap, local_bkg=bkg_stats.median)
            x, y = ap_stats.centroid

        aperture = CircularAperture((x, y), r=ap_r)
        annulus_aperture = CircularAnnulus((x, y), r_in=an_i, r_out=an_o)

        # Perform aperture photometry
        phot_table = aperture_photometry(data, aperture)
        bkgstats = ApertureStats(data, annulus_aperture, sigma_clip=sigclip)

        # Calculate the background in the annulus
        bkg_mean = bkgstats.mean
        bkg_sum = bkg_mean * aperture.area

        # Subtract the pedestal from the background for the error calculation
        pedestal = hdr.get('PEDESTAL', 0)  # Default pedestal value if not found
        bkg_mean_nopedestal = bkg_mean-pedestal
        bkg_sum_nopedestal = bkg_mean_nopedestal * aperture.area

        # Subtract the background from the aperture photometry
        source_sum = phot_table['aperture_sum'][0]*self.gain - bkg_sum*self.gain

        # A negative comparison star means the frame can't be used. A negative target (star 0)
        # is just noise around zero when it's faint: keep it, or the light curve is biased bright
        if source_sum < 0 and i == 0:
            detail(f"  target flux is negative on {os.path.basename(im)} ({source_sum:.0f}); frame kept")
        elif source_sum < 0:
            detail(f"  star {i}, pos=({x:.1f},{y:.1f}), "
                   f"ap_sum={phot_table['aperture_sum'][0]:.1f}, "
                   f"bkg_mean={bkg_mean:.1f}, bkg_sum={bkg_sum:.1f}, "
                   f"gain={self.gain}")
            return x, y, None, None, None, saturated, True

        # Error calculation (Poisson noise + background noise + read noise)
        error = np.sqrt((phot_table['aperture_sum'][0]-pedestal*aperture.area)*self.gain + ((aperture.area)/annulus_aperture.area)*bkg_sum_nopedestal*self.gain + aperture.area*self.rdnoise**2 + aperture.area**2/annulus_aperture.area*self.rdnoise**2)
        return x, y, source_sum, error, bkg_sum, saturated, False

    @staticmethod
    def _comp_numbers(df):
        """The comparison stars in a results table: [1, 2, ..., N] from its star_N_flux columns."""
        return sorted({int(m.group(1)) for c in df.columns
                       for m in [re.match(r'star_(\d+)_flux$', c)] if m and int(m.group(1)) > 0})

    def _relative_fluxes(self, results_df, verbose=True):
        """Target and comparison-star relative fluxes, their errors, and the
        normalised light curve (added as columns)."""
        # Rename the columns to remove the 'star_0_' prefix for the first star
        # and replace it with 'target_' for clarity
        results_df.rename(
        columns=lambda c: c.replace("star_0_", "target_")
        if c.startswith("star_0_") else c,
        inplace=True
        )

        # combine the comparison stars (however many there are; 5 by default)
        comps = PhotometryPipeline._comp_numbers(results_df)
        if not comps:
            raise ValueError('No comparison stars were measured (star_list_pix is empty?)')
        if getattr(self, 'comp_combine', 'robust') == 'sum' or len(results_df) == 0:
            total_flux = results_df[f'star_{comps[0]}_flux']
            for i in comps[1:]:
                total_flux = total_flux + results_df[f'star_{i}_flux']
            total_var = results_df[f'star_{comps[0]}_error']**2
            for i in comps[1:]:
                total_var = total_var + results_df[f'star_{i}_error']**2
            total_flux_err = np.sqrt(total_var)
            results_df['comps_used'] = ','.join(str(i) for i in comps)
            excess = 0.0          # plain sum: the old error bars (photon, sky, read noise only)
        else:
            total_flux, total_flux_err, used, excess = self._ensemble(results_df, comps, verbose)
            results_df['comps_used'] = used
        results_df['total_flux'] = total_flux

        # calculate the relative flux of the target star
        results_df['target_rel_flux']=results_df['target_flux']/results_df['total_flux']

        # calculate the relative flux of the comparison stars
        for i in comps:
            results_df[f'star_{i}_relflux'] = results_df[f'star_{i}_flux']/results_df['total_flux']

        #calculate the error on the relative flux (plus the target's own extra scatter, the same
        # fraction as the comparison stars show beyond photon noise; 0 with the plain sum)
        results_df['excess_scatter'] = excess
        results_df['target_relerror'] = np.sqrt(
            (results_df['target_error']/results_df['total_flux'])**2
            + results_df['target_rel_flux']**2 * ((total_flux_err/results_df['total_flux'])**2 + excess**2))

        # Normalize the relative flux
        mean_rel_flux, _, _, = sigma_clipped_stats(results_df['target_rel_flux'], sigma=  2.0)
        if mean_rel_flux <= 0 and verbose:
            print('WARNING: the target averages zero or negative flux, so its normalized light curve '
                  'means nothing; use target_rel_flux')
        results_df['norm_target_rel_flux'] = results_df['target_rel_flux']/mean_rel_flux
        results_df['norm_target_rel_flux_error'] = results_df['target_relerror']/abs(mean_rel_flux)
        return results_df

    MAG_MIN_SNR = 3.0            # find_mags: target below this S/N gets an upper limit, not a magnitude
    MIN_FRAMES_FOR_CHECKS = 10   # fewer frames than this: no scatter checks, photon-noise weights

    def _ensemble(self, df, comps, verbose=True):
        """The comparison-star ensemble ("total_flux") for each frame.

        1. Each comparison star is divided by its median flux for the night, so all of
           them sit near 1 and any of them can be left out of a frame without making
           the ensemble jump.
        2. Each star's frame-to-frame scatter relative to the others (point-to-point, from
           the ratios between pairs of stars, on the clearer half of the night only, so
           slow drifts and patchy cloud don't count)
           is compared with what its error bars predict plus the extra scatter all the
           stars share (scintillation, flat-field errors).
           A star more than comp_rms_cut x that is dropped for the whole night
           (worst first, re-checking after each; at least 2 stars are kept).
           Slow variation (light curve averaged in ~20 time bins, which keeps eclipses and
           trends but averages away frame-to-frame noise): a star is dropped if it varies by
           more than comp_var_limit (1% rms) against every other star AND 3x more than the
           other stars vary among themselves (patchy cloud and colour-dependent extinction
           make ALL stars wander); a star over 1% that isn't an outlier is only warned about.
        3. The stars are weighted by brightness, exactly as the plain sum does, so on a
           night where nothing is dropped or clipped the result IS the plain sum.
           (Weighting by measured scatter was tried and dropped: under patchy cloud it
           favours whichever stars agree with the majority, which can be a different
           part of the sky from the target, and doubled the scatter in tests.)
        4. On each frame, a star that is more than comp_frame_clip sigma off from the
           others (cosmic ray, satellite, bad pixel) is left out of that frame.
        The ensemble is scaled by the summed median fluxes of the stars used, so
        total_flux has the same size as the old plain sum.
        5. The extra scatter all the stars show beyond photon noise (flat-field errors,
           scintillation, sky) is measured on the clearer half of the night and added to
           the error bars, as a fraction of each star's flux.
        Returns total_flux, total_flux_err, a 'comps_used' string per frame, and the extra
        scatter (fraction per star)."""
        F = np.array([df[f'star_{i}_flux'].to_numpy(float) for i in comps])     # (stars, frames)
        jd = df['Julian_Date'].to_numpy(float) if 'Julian_Date' in df else np.arange(len(df), dtype=float)
        tord = np.argsort(jd, kind='stable')     # frames in time order
        E = np.array([df[f'star_{i}_error'].to_numpy(float) for i in comps])
        nst, nfr = F.shape
        med = np.nanmedian(F, axis=1)
        n = F / med[:, None]                    # normalised fluxes
        s = E / med[:, None]                    # their errors
        keep = np.ones(nst, bool)
        use = np.isfinite(n) & np.isfinite(s) & (s > 0)
        w = med.copy()                          # weights = brightness, the same as the plain sum
        notes = []

        def robust_rms(x):
            x = x[np.isfinite(x)]
            return 1.4826 * np.median(np.abs(x - np.median(x))) if len(x) else np.nan

        def own_variance(mask):
            """Each kept star's own frame-to-frame variance (normalised flux), from the
            point-to-point scatter of the ratios between PAIRS of stars: var(i/k) = var_i + var_k, so
            var_i = (var(i/k) + var(i/l) - var(k/l)) / 2 for any two other stars k, l.
            The median over all (k, l) pairs means one bad star can't distort the others."""
            idx = np.flatnonzero(mask)
            pv = {}
            for x in idx:
                for y in idx:
                    if x < y:
                        with np.errstate(invalid='ignore', divide='ignore'):
                            r = (n[x] / n[y])[tord][clear[tord]]
                        r = r / np.nanmedian(r)
                        # frame-to-frame changes only: slow drifts (colour/airmass, cloud,
                        # eclipses, trends) cancel between neighbouring frames
                        pv[x, y] = pv[y, x] = robust_rms(np.diff(r))**2 / 2
            var = np.full(nst, np.nan)
            for i in idx:
                o = idx[idx != i]
                est = [(pv[i, k] + pv[i, l] - pv[k, l]) / 2 for a_, k in enumerate(o) for l in o[a_ + 1:]]
                var[i] = np.median(est)
            return var, pv

        def binned_rms(r):
            """RMS of the light curve r averaged in ~20 time bins (frames in time order).
            Frame-to-frame noise averages away; eclipses and trends don't."""
            order = np.argsort(jd)
            x = r[order]; x = x[np.isfinite(x)]
            nb = max(3, len(x) // 20)
            k = len(x) // nb
            if k < 4:
                return np.nan
            means = x[:k * nb].reshape(k, nb).mean(axis=1)
            return np.std(means / np.median(means))

        checks = nst >= 3 and nfr >= self.MIN_FRAMES_FOR_CHECKS
        if not checks and verbose:
            print(f"Comparison stars: {nst} star(s), {nfr} frames - too few to check them; "
                  f"plain sum used")
        # The whole-night check only looks at the clearer half of the night: a bad star
        # (variable, on a bad column) is bad on clear frames too, while patchy cloud,
        # which makes good stars in different parts of the field disagree, isn't.
        transp = np.nanmedian(n, axis=0)
        clear = transp >= np.nanmedian(transp)
        if clear.sum() < self.MIN_FRAMES_FOR_CHECKS:
            clear = np.ones(nfr, bool)
        phot = np.nanmedian(np.where(use[:, clear], s[:, clear], np.nan)**2, axis=1)   # photon-noise variance
        if checks:
            # 2. whole-night check, dropping the worst star and re-checking
            while True:
                idx = np.flatnonzero(keep)
                var, pv = own_variance(keep)
                # extra scatter shared by all the stars (median, so one bad star can't set it)
                floor2 = np.median(np.maximum(var[idx] - phot[idx], 0.0))
                excess = np.sqrt(np.maximum(var, 0) / (phot + floor2))
                worst = idx[np.nanargmax(excess[idx])]
                # ...and it must disagree with EVERY other star: a good star in a different
                # cloud patch from most of the others still agrees with its neighbours there
                pv_all = own_variance(np.ones(nst, bool))[1]     # pairs with every star, dropped ones too,
                pair_excess = min(np.sqrt(pv_all[worst, k] / (phot[worst] + phot[k] + 2 * floor2))
                                  for k in range(nst) if k != worst)   # so one drop can't cascade
                if keep.sum() > 2 and excess[worst] > self.comp_rms_cut and pair_excess > self.comp_rms_cut / 2:
                    keep[worst] = False
                    notes.append(f"star {comps[worst]} dropped: {excess[worst]:.1f}x the expected scatter")
                    continue
                break
        w = np.where(keep, w, 0.0)

        # Slower variation (an eclipse, a trend), from the light curve averaged in ~20 time
        # bins (frame-to-frame noise averages away, eclipses and trends don't). Patchy cloud
        # and colour-dependent extinction (stars of different colour drift apart as the
        # airmass changes) also cause slow wandering, but in ALL the stars. So a star is
        # dropped only if it wanders by more than comp_var_limit against every other star
        # AND by over 3x as much as the other stars wander among themselves; otherwise,
        # if it wanders by more than comp_var_limit, it is only warned about.
        warnings_ = []
        if checks:
            def wander_of(i):
                vals = []
                for k in range(nst):               # every star as a witness, dropped ones too
                    if k != i:
                        with np.errstate(invalid='ignore', divide='ignore'):
                            vals.append(binned_rms(n[i] / n[k]))
                return np.nanmin(vals) if np.any(np.isfinite(vals)) else np.nan
            while True:
                idx = np.flatnonzero(keep)
                wv = np.array([wander_of(i) if keep[i] else np.nan for i in range(nst)])
                if not np.any(np.isfinite(wv)):
                    break
                worst = int(np.nanargmax(wv))
                rest = idx[idx != worst]
                typical = np.nanmedian([binned_rms(n[x] / n[y]) for a_, x in enumerate(rest)
                                        for y in rest[a_ + 1:]]) if len(rest) >= 2 else np.nan
                if (keep.sum() > 2 and wv[worst] > self.comp_var_limit
                        and np.isfinite(typical) and wv[worst] > 3 * typical):
                    keep[worst] = False
                    notes.append(f"star {comps[worst]} dropped: its light curve varies slowly by "
                                 f"{100 * wv[worst]:.1f}% (rms, time-binned), {wv[worst] / typical:.0f}x "
                                 f"as much as the other stars")
                    continue
                break
            for i in np.flatnonzero(keep):
                if wv[i] > self.comp_var_limit:
                    warnings_.append(f"star {comps[i]} varies slowly by {100 * wv[i]:.1f}% (rms, time-binned) "
                                     f"against every other star, but so do the others (clouds or colour?); "
                                     f"kept. Drop it with exclude/--exclude if it's variable")
            w = np.where(keep, w, 0.0)

        # 4. per-frame clipping: on each frame, a star is left out if its ratio to EVERY
        #    other star used on that frame is more than comp_frame_clip sigma from that
        #    pair's usual ratio (sigma = the pair's real spread over the night, bad
        #    stretches included). A cosmic ray or satellite makes one star disagree with
        #    all the others; patchy cloud leaves stars agreeing with their neighbours.
        #    Worst offender first, then the frame is re-checked.
        used = use & keep[:, None]
        clipped = {}
        if checks:
            kidx = np.flatnonzero(keep)
            pair_usual, pair_sig = {}, {}
            for x in kidx:
                for y in kidx:
                    if x < y:
                        with np.errstate(invalid='ignore', divide='ignore'):
                            r = n[x] / n[y]
                        m_ = np.nanmedian(r)
                        sig = sigma_clipped_stats(r / m_, sigma=self.comp_frame_clip, maxiters=5)[2]
                        pair_usual[x, y], pair_sig[x, y] = m_, sig
                        pair_usual[y, x], pair_sig[y, x] = 1 / m_, sig
            for j in range(nfr):
                while used[:, j].sum() > 2:
                    cand = np.flatnonzero(used[:, j])
                    zmin = np.empty(len(cand))
                    for a_, i in enumerate(cand):
                        zmin[a_] = min(abs(n[i, j] / n[k, j] / pair_usual[i, k] - 1) / pair_sig[i, k]
                                       for k in cand if k != i)
                    a_ = int(np.nanargmax(zmin))
                    if zmin[a_] > self.comp_frame_clip:
                        used[cand[a_], j] = False
                        clipped[comps[cand[a_]]] = clipped.get(comps[cand[a_]], 0) + 1
                    else:
                        break

        # 5. Extra scatter beyond photon noise (flat-field errors, scintillation, sky-subtraction
        #    errors), the same fraction for every star: from the TOTAL scatter of the ratios
        #    between pairs of kept stars on the clearer half of the night (slow flat-field
        #    wander counts; most cloud patchiness doesn't), minus their photon noise.
        #    var(i/k) = phot_i + phot_k + 2 x excess, so excess = median over pairs.
        excess2 = 0.0
        kidx = np.flatnonzero(keep)
        if nfr >= self.MIN_FRAMES_FOR_CHECKS and len(kidx) >= 2:
            ests = []
            for a_, x in enumerate(kidx):
                for y in kidx[a_ + 1:]:
                    with np.errstate(invalid='ignore', divide='ignore'):
                        r = n[x, clear] / n[y, clear]
                    v = robust_rms(r / np.nanmedian(r))**2
                    ph = np.nanmedian(s[x, clear]**2 + s[y, clear]**2)
                    ests.append((v - ph) / 2)
            if ests and np.isfinite(np.median(ests)):
                excess2 = max(0.0, float(np.median(ests)))

        # the ensemble, scaled to the summed median fluxes of the stars kept
        ww = np.where(used, w[:, None], 0.0)
        sw = ww.sum(axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            ens = np.sum(ww * np.nan_to_num(n), axis=0) / sw
            # photon errors, plus each star's extra scatter (fraction excess of its flux)
            ens_err = np.sqrt(np.sum(ww**2 * (np.nan_to_num(s)**2 + excess2 * np.nan_to_num(n)**2), axis=0)) / sw
        scale = med[keep].sum()
        used_str = [','.join(str(comps[i]) for i in np.flatnonzero(used[:, j])) for j in range(nfr)]

        if verbose and excess2 > 0:
            print(f"Extra scatter beyond photon noise (flat field, scintillation, sky): "
                  f"{100 * np.sqrt(excess2):.2f}% per star, included in the error bars")
        if verbose and checks:
            for wmsg in warnings_:
                print('Comparison stars: WARNING ' + wmsg)
            if not notes and not clipped and not warnings_:
                print(f"Comparison stars: all {nst} behaved (no star dropped or clipped)")
            for note in notes:
                print('Comparison stars: ' + note)
            if clipped:
                print('Comparison stars: left out of single frames: ' + ', '.join(
                    f"star {k} on {v} frame{'s' if v > 1 else ''}" for k, v in sorted(clipped.items())))
        return ens * scale, ens_err * scale, used_str, np.sqrt(excess2)

    def _photometry(self, filt, mode,
                    save=True,
                    plot=True,
                    save_ref_star_coords=False,
                    display_apertures=False,
                    HJD=False,
                    use_hdr_ap=False,
                    large_ap=False,
                    errorshow=True,
                    title=None,
                    non_sidereal=False):
        """The photometry loop behind perform_phot ('phot'), perform_var_fwhm_phot
        ('var_fwhm') and find_mags ('mags'); see _MODES for how they differ."""
        m = self._MODES[mode]
        images = self._load_images(filt)
        if not images:
            raise FileNotFoundError(f"No images for filter {filt}")
        ref = self.ref_image or images[0]
        hdr = self._read_header(ref)
        wcs = WCS(hdr)
        # convert pix->world->pix for all (comparison stars' sky positions, from the reference frame)
        coords = [wcs.all_pix2world(x, y, 0) for x, y in self.star_list_pix]
        comp_coords = list(coords)
        # add the target star to the list
        if self.target_name is None:
            try:
                target_name = hdr['BLKNAME']
            except KeyError:
                target_name = hdr['OBJECT']
            detail('Target Name:', target_name)
        else:
            target_name = self.target_name
            detail('Target Name:', target_name)
        # Convert the target coordinates to degrees
        if not non_sidereal:
            ra, dec = self._target_radec(target_name)
            coords = [(ra, dec)] + coords
        else:
            # Moving target: its position at every frame's mid-exposure (UTC), in one query
            ephem = self._horizons_radec([self._mid_time(self._read_header(im)).jd for im in images])
        all_results = []

        # Loop over each image file
        for im in images:
            hdr = self._read_header(im)
            exptime = hdr['EXPTIME']
            jd = self._mid_time(hdr).jd  # true mid-exposure (pyscope DATE-OBS/JD = end of readout)
            if non_sidereal:
                ra, dec = ephem[jd]
                detail('Target RA:', ra)
                detail('Target Dec:', dec)
                coords = [(ra, dec)] + comp_coords
            data = self._get_data(im)
            wcs = WCS(hdr)
            xy = [wcs.all_world2pix(ra, dec, 0) for ra, dec in coords]
            if save_ref_star_coords:
                # Sky positions of the target and comparison stars, as <title>_ref_star_coords.csv
                star_list_saving = pd.DataFrame(coords, columns=['RA', 'Dec'])
                name = (title if title is not None else str(target_name).replace(' ', '_')) + '_ref_star_coords.csv'
                star_list_saving.to_csv(self.file_dir + '/' + name, index=False)
                detail('Saving reference star coordinates to', name)
            if HJD:
                jd = self._bjd_tdb(hdr, SkyCoord(*coords[0], unit='deg'))  # HJD flag now returns BJD_TDB
            if mode == 'var_fwhm':
                ap_r, an_i, an_o = self._var_fwhm_apertures(im, xy, data, title)
            file_results = {'file': im, 'Julian_Date': jd}
            sigclip = SigmaClip(sigma=3., maxiters=10)
            skip_file = False
            saturated_stars, negative_star = [], None
            # Begin WCS Check:
            try:
                header=self._read_header(im)
                wcs = WCS(header)
                # If WCS has no celestial axes, this will fail
                if not wcs.has_celestial:
                    raise ValueError("No celestial WCS")
                # Try a world → pixel transform as a functional test
                x1, y1 = wcs.all_world2pix(ra,dec,0)
                # Catch NaNs
                if not (x1 == x1 and y1 == y1):
                    raise ValueError("NaN pixel coordinates")
            except Exception:
                once("WCS Failure; skipping file: ", im)
                skip_file=True
                continue

            # Aperture and annulus radii (var_fwhm: from the FWHM, above)
            if mode != 'var_fwhm':
                if use_hdr_ap:   # the FWHM apertures from perform_var_fwhm_phot
                    ap_r = int(self._frame_value(title, im, hdr, 'AP_R'))
                    an_i = int(self._frame_value(title, im, hdr, 'AN_R1'))
                    an_o = int(self._frame_value(title, im, hdr, 'AN_R2'))
                else:
                    ap_r = self.ap_radius
                    an_i = self.an_inner
                    an_o = self.an_outer
                if large_ap:
                    fwhm = self._frame_value(title, im, hdr, 'AP_FWHM', default=np.nan)
                    ap_r, an_i, an_o = self._large_apertures(fwhm, ap_r, an_i, an_o, large_ap)

            # Measure each star
            for i, (x, y) in enumerate(xy):
                x, y, source_sum, error, bkg_sum, saturated, negative = self._measure_star(
                    data, hdr, im, i, x, y, ap_r, an_i, an_o, sigclip, m['recenter_msg'])
                if saturated:
                    skip_file = True
                    saturated_stars.append(i)
                if negative:
                    skip_file = True
                    negative_star = i
                    break

                if m['magnitudes']:
                    # Turn into a calibrated magnitude
                    hdr = self._read_header(im)
                    try:
                        scale = self._frame_value(title, im, hdr, 'SCALE')
                    except KeyError:
                    #    If the scale is not found (run calc_ap_ratio first), set it to 1
                        scale = 1.0
                        once('Scale (aperture correction) not found, using default value of 1.0')
                    try:
                        zpmag = hdr['ZMAG']
                        zpmag_err = hdr['ZMAGERR']
                        with np.errstate(invalid='ignore', divide='ignore'):   # target flux <= 0: no magnitude
                            source_mag = -2.5 * np.log10(scale*source_sum / exptime)
                            source_mag_err = 1.0857 * error / source_sum
                        source_mag_cor = source_mag + zpmag
                        source_mag_cor_err = np.sqrt(source_mag_err**2 + zpmag_err**2)
                        if i == 0:
                            # Target fainter than MAG_MIN_SNR sigma: a magnitude (and its error,
                            # which goes as 1/flux) means nothing, so leave it blank and give
                            # the upper limit, the magnitude of a MAG_MIN_SNR-sigma flux
                            mag_limit = np.nan
                            if source_sum < self.MAG_MIN_SNR * error:
                                mag_limit = -2.5 * np.log10(scale*self.MAG_MIN_SNR*error / exptime) + zpmag
                                source_mag_cor = source_mag_cor_err = np.nan
                        file_results[f'star_{i}_mag'] = source_mag_cor
                        file_results[f'star_{i}_mag_error'] = source_mag_cor_err
                        if i == 0:
                            file_results['star_0_mag_limit'] = mag_limit
                    except KeyError:
                        # If the zero point magnitude or zero point error is not found in the header, skip this file
                        detail('Zero point magnitude or error not found in header of ', im)

                # Store the results with dynamic column names
                file_results[f'star_{i}_x'] = x
                file_results[f'star_{i}_y'] = y
                file_results[f'star_{i}_flux'] = source_sum
                file_results[f'star_{i}_error'] = error
                file_results[f'star_{i}_background'] = bkg_sum

            # Optionally, display the image with the apertures and annuli (set flag to True)
            # This is useful for checking the positions of the stars are correct
            if display_apertures:
                if m['big_display']:
                    # set the figure size to be 10x10 inches
                    plt.figure(figsize=(10, 10))
                plt.imshow(data, vmin=np.percentile(data, 5), vmax=np.percentile(data, 99), cmap='viridis')
                for (x, y) in self.star_list_pix:
                    aperture = CircularAperture((x, y), r=ap_r)
                    annulus_aperture = CircularAnnulus((x, y), r_in=an_i, r_out=an_o)
                    aperture.plot(color='blue', lw=1.5)
                    annulus_aperture.plot(color='red', lw=1.5)
                plt.show()

            # Drop frames with a saturated star or a negative comparison star
            if m['drop_bad_frames'] and skip_file:
                once(f"Skipping {im} due to {self._skip_reason(saturated_stars, negative_star)}, "
                     f"image should be inspected.")
                continue
            all_results.append(file_results)

        if mode == 'var_fwhm':
            self._save_frame_table(title)

        # Convert the results to a DataFrame and add the relative fluxes
        results_df = self._relative_fluxes(pd.DataFrame(all_results), verbose=(save or plot) and mode != 'mags')

        # Save the results to a CSV file
        if save:
            results_df.to_csv(self.file_dir + '/' + title + m['results'] + filt + '.csv', index=False)

        if plot and m['can_plot']:
            #Plot the relative flux
            if errorshow:
                plt.errorbar(results_df['Julian_Date'], results_df['target_rel_flux'], yerr=results_df['target_relerror'], fmt='o')
            else:
                plt.scatter(results_df['Julian_Date'], results_df['target_rel_flux'])
            plt.xlabel('Julian Date')
            plt.ylabel('Relative Flux')
            plt.show()
        # Return the results DataFrame
        return results_df if m['returns_table'] else None

    def perform_phot(self, filt,
                     save=True,
                     plot=True,
                     save_ref_star_coords=False,
                     display_apertures=False,
                     HJD = False,
                     use_hdr_ap = False,
                     large_ap = False,
                     errorshow = True,
                     title = None,
                     non_sidereal = False):
        '''
        Perform relative photometry on a set of images, with the configured
        apertures (or, with use_hdr_ap, the FWHM apertures from perform_var_fwhm_phot,
        read from <title>FrameInfo.csv, or the header for frames from older runs). large_ap (for
        calc_ap_ratio) = a multiple of the FWHM, at least 3 (True means 4): the aperture
        becomes large_ap x FWHM, with its own sky ring just outside it.
        By default the code will save to a csv file and plot results, this can be turned off with flags
        '''
        return self._photometry(filt, 'phot', save=save, plot=plot,
                                save_ref_star_coords=save_ref_star_coords,
                                display_apertures=display_apertures, HJD=HJD,
                                use_hdr_ap=use_hdr_ap, large_ap=large_ap,
                                errorshow=errorshow, title=title, non_sidereal=non_sidereal)

    def find_fwhm(self, image, positions, size=30, data=None):
        """
        Computes approximate FWHM of stars by:
        1) subtracting a clipped background
        2) building a 1-D radial profile in a few bins
        3) finding the radius where profile crosses half-max
        """
        # data: the image's pixels if the caller already has them (saves reading the file again)
        data = (self._get_data(image) if data is None else data).astype(float)
        fwhm_list = []
        # make a sensible set of annular radii
        # (you only need one bin per pixel)
        radii = np.arange(size+1)

        for x0,y0 in positions:
            # centroid the star
            ap_stats = ApertureStats(data, CircularAperture((x0, y0), r=10), sigma_clip=SigmaClip(sigma=3))
            x0, y0 = ap_stats.centroid
            if np.isnan(x0) or np.isnan(y0):
                detail(f"  FWHM centroid failed for star at {x0}, {y0} on image {image}, skipping")
                continue
            x0,y0 = int(x0), int(y0)
            # stamp boundary check
            if x0-size<0 or x0+size>=data.shape[1] or y0-size<0 or y0+size>=data.shape[0]:
                continue

            stamp = data[y0-size:y0+size+1, x0-size:x0+size+1]
            # mask out the core so bg estimate isn't biased
            yy, xx = np.mgrid[:stamp.shape[0], :stamp.shape[1]]
            core = ((yy-size)**2 + (xx-size)**2) < (size/4)**2
            _, med, _ = sigma_clipped_stats(stamp, mask=core, sigma=3, maxiters=5)
            stamp -= med

            # build a quick radial profile
            rp = RadialProfile(stamp, (size, size), radii, mask=None)
            profile = rp.profile
            radius  = rp.radius

            # compute half‐maximum
            half = profile.max() / 2.0
            # find index of the peak
            peak_idx = np.nanargmax(profile)
            # look for the first bin below half *after* the peak
            candidates = np.where((profile < half) & (radius > radius[peak_idx]))[0]
            if len(candidates) == 0:
                # no valid half‐max crossing on the far side
                continue
            i = candidates[0]
            # now linearly interpolate between bin i-1 and i
            p1, p2 = profile[i-1], profile[i]
            r1, r2 = radius[i-1],   radius[i]
            rhalf = r1 + (half - p1) * (r2-r1) / (p2-p1)
            # full width at half max:
            fwhm_list.append(2 * rhalf)

        return fwhm_list

    ###                                   ###
    ### Variable FWHM Photometry Function ###
    ###                                   ###     
    def perform_var_fwhm_phot(self, filt,
        save_ref_star_coords = False,
        display_apertures = False,
        save = True,
        plot = True, # plot the results
        errorshow = True,
        title = None,
        non_sidereal = False):
        '''
        Function to perform variable FWHM photometry on images
        for images with focus issues
        may also work for windy or bouncy images
        THIS IS THE WORKHORSE FUNCTION FOR PHOTOMETRY, IT WILL DO THE WORK OF THE OTHER TWO FUNCTIONS
        (apertures from each frame's FWHM, recorded in <title>FrameInfo.csv as AP_R, AN_R1, AN_R2)
        '''
        return self._photometry(filt, 'var_fwhm', save=save, plot=plot,
                                save_ref_star_coords=save_ref_star_coords,
                                display_apertures=display_apertures,
                                errorshow=errorshow, title=title, non_sidereal=non_sidereal)

    def calc_ap_ratio(self, filt, larger_ap=None, mean=True, median=False, title = None, non_sidereal = False,
                      large_fwhm = 4):
        '''
        Calculate the ratio of fluxes between a larger and smaller aperture for a given filter.
        Neccessary if you are going to convert from relative flux to magnitudes.
        The larger aperture is large_fwhm x FWHM (default 4, never below 3), with its own sky ring
        just outside it. larger_ap (an old fixed radius in px) is no longer used.
        '''
        if larger_ap is not None and not getattr(self, '_larger_ap_noted', False):
            print(f"calc_ap_ratio: larger_ap={larger_ap} is no longer used; "
                  f"the larger aperture is {max(3, large_fwhm):g} x FWHM")
            self._larger_ap_noted = True
        # Uses AP_R, AN_R1, AN_R2 (and AP_FWHM) from the frame table (<title>FrameInfo.csv)
        df_small = self.perform_phot(filt, save=False, plot=False, use_hdr_ap=True, large_ap=False, title = title, non_sidereal = non_sidereal)
        df_large = self.perform_phot(filt, save=False, plot=False, use_hdr_ap=True, large_ap=large_fwhm, title = title, non_sidereal = non_sidereal)

        df = df_small.merge(df_large, on='file', suffixes=('_small','_large'))
        comps = self._comp_numbers(df_small)
        ratio_cols = [f'star_{i}_flux_ratio' for i in comps]
        for i in comps:
            df[f'star_{i}_flux_ratio'] = (
                df[f'star_{i}_flux_large'] / df[f'star_{i}_flux_small']
            )
            df[f'star_{i}_flux_ratio_err'] = np.sqrt(
                (df[f'star_{i}_error_large'] / df[f'star_{i}_flux_large'])**2 +
                (df[f'star_{i}_error_small'] / df[f'star_{i}_flux_small'])**2
            )

        if mean:
            df['mean_ratio'] = df[ratio_cols].mean(axis=1)
            df['mean_error'] = df[ratio_cols].std(axis=1)
            for fn, scale, err in zip(df['file'], df['mean_ratio'], df['mean_error']):
                self._set_frame_info(title, fn, SCALE=float(scale), SC_ERR=float(err))
            self._save_frame_table(title)

        if median:
            df['median_ratio'] = df[ratio_cols].median(axis=1)
            df['median_error'] = df[ratio_cols].std(axis=1)
            for fn, scale, err in zip(df['file'], df['median_ratio'], df['median_error']):
                self._set_frame_info(title, fn, SCALE=float(scale), SC_ERR=float(err))
            self._save_frame_table(title)

        return df


    def find_mags(self, filt, save = True, save_ref_star_coords = False, display_apertures = False, HJD = False, use_hdr_ap = True, title = None, non_sidereal = False):
        '''
        Find the apparent magnitudes of the stars in the image
        Can only be done after you have done the photometry and the aperture ratio has been calculated
        (uses SCALE from <title>FrameInfo.csv and ZMAG/ZMAGERR from the header;
        saves <title>Results_Cal_<filt>.csv).
        Where the target is below MAG_MIN_SNR (3) sigma, target_mag and target_mag_error are
        blank and target_mag_limit holds the 3-sigma upper limit (the target is fainter than that)
        '''
        return self._photometry(filt, 'mags', save=save, save_ref_star_coords=save_ref_star_coords,
                                display_apertures=display_apertures, HJD=HJD,
                                use_hdr_ap=use_hdr_ap, title=title, non_sidereal=non_sidereal)



##################################
### Light Curve Plotting Class ###
##################################

class LightCurvePlotter:

    @staticmethod
    def plot_relative(file_dir, filt, comp_stars=False, title=None, phase = False, period = None, phase_zero = None, save_path = "", errorshow = True,
                      comp_labels=None):
        """comp_labels: what to call each comparison star in the plot's key, in the
        order they were used (photstars passes the check-plot numbers, which are what
        use/exclude take); default: the photometry's own numbers, star 1, star 2, ..."""
        # If filters are not provided, set it to ['g', 'r', 'i']
        if phase == True:
            comp_stars = False
        if filt is None:
            detail('No filters provided. Using default filters: g, r, i')
            filt = ['g', 'r', 'i']
        else:
            detail('Using filters:', filt)

        # Check if g is in the filters list
        try:
            lc_g = pd.read_csv(file_dir + '/' + title + 'Results_g.csv')
            if phase:
                if phase_zero is None:
                    print("phase=True but period or phase_zero is None; skipping phase.")
                    phase = False
                if period is None:
                    print("phase=True but period is None; skipping phase.")
                    phase = False
                lc_g['phase'] = (lc_g['Julian_Date'] - phase_zero) / period % 1
                # sort by phase
                lc_g = lc_g.sort_values(by=['phase'])
                plt.scatter(lc_g['phase'], lc_g['norm_target_rel_flux'], label='g', color='green')
                if errorshow:
                    plt.errorbar(lc_g['phase'], lc_g['norm_target_rel_flux'], yerr=lc_g['norm_target_rel_flux_error'], fmt='o', color='green')
                plt.xlabel('Phase')
            else:
                lc_g = lc_g.sort_values(by=['Julian_Date'])
                if errorshow:
                    plt.errorbar(lc_g['Julian_Date'], lc_g['norm_target_rel_flux'], yerr=lc_g['norm_target_rel_flux_error'], fmt='o', label='g', color='green')
                else:
                    plt.scatter(lc_g['Julian_Date'], lc_g['norm_target_rel_flux'], label='g', color='green')
                plt.plot(lc_g['Julian_Date'], lc_g['norm_target_rel_flux'], color='green')
                plt.xlabel('Julian Date')
        except FileNotFoundError:
            detail('No g filter data found. Skipping g filter.')
        try:
            lc_r = pd.read_csv(file_dir + '/' + title + 'Results_r.csv')
            detail("Exact columns:", lc_r.columns.tolist())
            if phase:
                if phase_zero is None:
                    print("phase=True but period or phase_zero is None; skipping phase.")
                    phase = False
                if period is None:
                    print("phase=True but period is None; skipping phase.")
                    phase = False
                lc_r['phase'] = (lc_r['Julian_Date'] - phase_zero) / period % 1
                # sort by phase
                lc_r = lc_r.sort_values(by=['phase'])
                plt.scatter(lc_r['phase'], lc_r['norm_target_rel_flux'], label='r', color='red')
                if errorshow:
                    plt.errorbar(lc_r['phase'], lc_r['norm_target_rel_flux'], yerr=lc_r['norm_target_rel_flux_error'], fmt='o', color='red')
                plt.xlabel('Phase')
            else:
                lc_r = lc_r.sort_values(by=['Julian_Date'])
                if errorshow:
                    plt.errorbar(lc_r['Julian_Date'], lc_r['norm_target_rel_flux'], yerr=lc_r['norm_target_rel_flux_error'], fmt='o', label='r', color='red')
                else:
                    plt.scatter(lc_r['Julian_Date'], lc_r['norm_target_rel_flux'], label='r', color='red')
                plt.plot(lc_r['Julian_Date'], lc_r['norm_target_rel_flux'], color='red')
                plt.xlabel('Julian Date')
        except FileNotFoundError:
            detail('No r filter data found. Skipping r filter.')
        try:
            lc_i = pd.read_csv(file_dir + '/' + title + 'Results_i.csv')
            if phase:
                if phase_zero is None:
                    print("phase=True but period or phase_zero is None; skipping phase.")
                    phase = False
                if period is None:
                    print("phase=True but period is None; skipping phase.")
                    phase = False
                lc_i['phase'] = (lc_i['Julian_Date'] - phase_zero) / period % 1
                # sort by phase
                lc_i = lc_i.sort_values(by=['phase'])
                plt.scatter(lc_i['phase'], lc_i['norm_target_rel_flux'], label='i', color='purple')
                if errorshow:
                    plt.errorbar(lc_i['phase'], lc_i['norm_target_rel_flux'], yerr=lc_i['norm_target_rel_flux_error'], fmt='o', color='purple')
                plt.xlabel('Phase')
            else:
                lc_i = lc_i.sort_values(by=['Julian_Date'])
                if errorshow:
                    plt.errorbar(lc_i['Julian_Date'], lc_i['norm_target_rel_flux'], yerr=lc_i['norm_target_rel_flux_error'], fmt='o', label='i', color='purple')
                else:
                    plt.scatter(lc_i['Julian_Date'], lc_i['norm_target_rel_flux'], label='i', color='purple')
                plt.plot(lc_i['Julian_Date'], lc_i['norm_target_rel_flux'], color='purple')
                plt.xlabel('Julian Date')
        except FileNotFoundError:
            detail('No i filter data found. Skipping i filter.')

        # If comp_stars is True, plot the comparison stars (however many there are)
        comp_handles = {}
        # comparison-star colours: blue, orange, purple, brown, a lighter green than the
        # target's g, cyan, olive, grey (no red: that's the target's r)
        comp_colours = ['C0', 'C1', 'C4', 'C5', 'C2', 'C9', 'C8', 'C7']
        comp_colour = lambda i: comp_colours[(i - 1) % len(comp_colours)]
        if comp_stars:
            for band in ('g', 'r', 'i'):
                try:
                    lc = pd.read_csv(file_dir + '/' + title + f'Results_{band}.csv')
                    lc = lc.sort_values(by=['Julian_Date'])
                    for i in PhotometryPipeline._comp_numbers(lc):
                        h = plt.scatter(lc['Julian_Date'], lc[f'star_{i}_relflux']/np.mean(lc[f'star_{i}_relflux']),
                                        alpha=0.2, color=comp_colour(i))
                        comp_handles.setdefault(i, h)
                except FileNotFoundError:
                    detail(f'No {band} filter data found. Skipping {band} filter.')

        plt.ylabel('Normalized Relative Flux')
        target_key = plt.legend()
        # Key for the comparison stars, beside the plot: the check-plot numbers when
        # photstars passes them (comp_labels), else the photometry's own numbering
        if comp_handles:
            from matplotlib.lines import Line2D
            order = sorted(comp_handles)
            if comp_labels is not None and len(comp_labels) >= len(order):
                names, key_title = [str(comp_labels[i - 1]) for i in order], 'Comp stars\n(check-plot no.)'
            else:
                names, key_title = [f'star {i}' for i in order], 'Comp stars'
            proxies = [Line2D([], [], marker='o', linestyle='', color=comp_colour(i), alpha=0.2) for i in order]
            plt.gca().add_artist(target_key)
            plt.legend(proxies, names, title=key_title, loc='upper left', bbox_to_anchor=(1.01, 1),
                       fontsize=9, title_fontsize=9, borderaxespad=0)
        # convert ut to JD
        # ut_start = '2025-05-16T04:30:00'
        # ut_end = '2025-05-16T08:42:30'

        # jd_start = Time(ut_start, format='isot', scale='utc').jd
        # jd_end = Time(ut_end, format='isot', scale='utc').jd
        # # Plot the vertical lines
        # plt.axvline(x=jd_start, color='black', linestyle='--', label='Start Time')
        # plt.axvline(x=jd_end, color='black', linestyle='--', label='End Time')
        # # fill the area between the lines
        # plt.fill_betweenx([0, 1.5], jd_start, jd_end, color='blue', alpha=0.2)
        # Give labels to the axes and a title
        if title is None:
            plt.title('Light Curve')
            plt.show()
        else:
            plt.title(title)
        title = title.replace(' ', '_')
        if phase:
            plt.savefig(save_path + "/"  + title +"_" + "_phased.png", bbox_inches='tight')
            plt.show()
        else:
            plt.savefig(save_path + "/" + title +"_" + "_unphased.png", bbox_inches='tight')
            plt.show()



    @staticmethod
    def plot_absolute(
        file_dir: str,
        filt=None,
        title: str = None,
        phase: bool = False,
        period: float = None,
        phase_zero: float = None
    ):
        """
        Scatter‐plots the apparent magnitudes for all filters together,
        optionally phase‐folded. Where the target is below 3 sigma, an
        open triangle is drawn at that frame's 3-sigma limit, with an arrow below
        (the target is fainter than that); paler where it's below 1 sigma.
        """
        # Title default
        if title is None:
            title = 'Absolute Light Curve'

        # Which bands?
        bands = filt if filt is not None else ['g','r','i']
        colors = {'g':'green','r':'red','i':'purple'}

        # If phase‐fold requested without all params, disable it
        if phase and (period is None or phase_zero is None):
            print("phase=True but missing period/phase_zero; plotting un‐folded.")
            phase = False

        xlabel = 'Phase' if phase else 'Julian Date'

        plt.figure(figsize=(8,5))
        below = False          # any points below 3 sigma?
        for band in bands:
            csv_path = os.path.join(file_dir + '/' + title + f'Results_Cal_{band}.csv')
            if not os.path.exists(csv_path):
                detail(f'No {band} data at {csv_path}, skipping.')
                continue

            df = pd.read_csv(csv_path)
            # must have these columns:
            if any(col not in df.columns for col in ('Julian_Date','target_mag','target_mag_error')):
                print(f"Missing columns in {csv_path}; need Julian_Date, target_mag, target_mag_error.")
                continue

            # build a small working copy
            df2 = df[['Julian_Date','target_mag','target_mag_error']].copy()
            df2 = df2.dropna(subset=['target_mag', 'target_mag_error'])
            # non-detections: the rows with a 3-sigma limit (not in files from older versions)
            lim = (df.dropna(subset=['target_mag_limit']) if 'target_mag_limit' in df.columns
                   else df.iloc[:0])

            if phase:
                df2['phase'] = ((df2['Julian_Date'] - phase_zero) / period) % 1
                df2.sort_values('phase', inplace=True)
                x = df2['phase']
            else:
                df2.sort_values('Julian_Date', inplace=True)
                x = df2['Julian_Date']

            # scatter the points
            plt.scatter(x, df2['target_mag'],
                        label=band,
                        color=colors.get(band,'black'),
                        alpha=0.8)
            # add error bars
            plt.errorbar(x, df2['target_mag'],
                        yerr=df2['target_mag_error'],
                        fmt='none',
                        ecolor=colors.get(band,'black'),
                        alpha=0.6)
            # Below 3 sigma: an open triangle at that frame's 3-sigma limit, with an arrow below
            # (the target is fainter than this); paler where the flux is below 1 sigma or negative
            if len(lim):
                below = True
                xlim = ((lim['Julian_Date'] - phase_zero) / period) % 1 if phase else lim['Julian_Date']
                ylim = lim['target_mag_limit']
                faint = lim['target_flux'] < lim['target_error']
                c = colors.get(band, 'black')
                for sel, alpha, what in ((~faint, 0.8, 'below 3σ'), (faint, 0.35, 'below 1σ')):
                    if sel.any():
                        plt.scatter(xlim[sel], ylim[sel], marker='v', facecolors='none', edgecolors=c,
                                    alpha=alpha, label=f'{band} {what} (at 3σ limit)')
                    for x_, y_ in zip(xlim[sel], ylim[sel]):
                        plt.annotate('', xy=(x_, y_ + 0.35), xytext=(x_, y_),
                                     arrowprops=dict(arrowstyle='->', color=c, alpha=alpha, shrinkA=0, shrinkB=0))
                plt.scatter(xlim, ylim + 0.4, alpha=0)      # keeps the arrows inside the axes

        plt.xlabel(xlabel)
        plt.ylabel('Apparent Magnitude')
        plt.gca().invert_yaxis()
        plt.title(title)
        if below:     # beside the plot, so it can't cover the points
            plt.legend(title="Filter", loc='upper left', bbox_to_anchor=(1.01, 1), borderaxespad=0)
        else:
            plt.legend(title="Filter")
        plt.tight_layout()
        plt.show()


# class ZPmagrunner:
#     """
#     Encapsulates calling an external ZP magnitude script across filter subfolders.
#     """
#     def __init__(self,
#                  base_dir: str,
#                  script_path: str,
#                  flags='--writeAVG'):
#         self.base_dir = base_dir
#         self.script = script_path
#         # normalize flags into a list of strings
#         if isinstance(flags, str):
#             # split a single string into ['--foo','--bar']
#             self.flags = shlex.split(flags)
#         else:
#             # assume it's already a list
#             self.flags = flags

#     def run(self, filt):
#         orig = os.getcwd()
#         target_dir = os.path.join(self.base_dir, filt)
#         print('Processing folder:', target_dir)
#         # build the command by unpacking the flags list
#         cmd = ['python', self.script, '.'] + self.flags
#         subprocess.run(cmd, cwd=target_dir, check=True)
#         os.chdir(orig)
