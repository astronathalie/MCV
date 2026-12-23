"""
quickphot: quick absolute aperture photometry. No comparison stars and no
aperture correction, and nothing is written to the image headers.

Give a list of sources, each with the image (or images) to measure it in:

    SOURCES = [
        ('DE CVn', '/path/to/DE_CVn_g_*.fts.fz'),           # name + one file or a wildcard
        ('QS Vir', '/path/to/qsvir_r_001.fts'),
        ('field star', '/path/to/field_g_*.fts', 201.3, 12.4),  # name, file, RA, Dec (deg) -> no SIMBAD lookup
    ]
    pipe = PhotometryPipeline(aperture_radius=8, annulus_inner=22, annulus_outer=30)
    results = pipe.run(SOURCES, save='quickphot_results.csv')

Each source-image pair gives one row in the results. Magnitudes use the zero
point already in each image header (ZMAG / ZMAGERR by default, see zmag_key
and zmagerr_key). Images without one use the rough generic zero point for
their filter (GENERIC_ZP; the zp_source column says which was used). Names without RA/Dec are resolved with SIMBAD (CDS, then
Harvard, then South Africa) and moved to the observation date with the
SIMBAD proper motion.
"""
from astropy.stats import sigma_clipped_stats
from astropy.io import fits
from photutils.aperture import ApertureStats, CircularAperture, CircularAnnulus, aperture_photometry
from photutils.centroids import centroid_sources, centroid_2dg
import matplotlib.pyplot as plt
import numpy as np
from astropy.stats import SigmaClip
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.wcs import WCS
import pandas as pd
import os
import glob
from astropy.time import Time
from photutils.profiles import RadialProfile
import warnings
from quietlog import detail, once  # detail: log only (screen with --verbose); once: repeats go to the log
import mirror_fallback  # noqa: F401  (SIMBAD/VizieR: CDS, then Harvard, then South Africa)
warnings.filterwarnings('ignore')
from astropy.visualization import ZScaleInterval, ImageNormalize
from astropy import coordinates as coord
from astroquery.simbad import Simbad

# Rough zero points for the RLMT 0.5 m (mag giving 1 e-/s, no airmass correction),
# used only when an image header has no ZMAG. Estimated from the AB photon flux,
# ~1400 cm^2 collecting area and ~45% total throughput; good to roughly +/-0.3 mag.
GENERIC_ZP = {'g': 22.85, 'r': 22.2, 'i': 21.15}
GENERIC_ZP_ERR = 0.3

RESULT_COLUMNS = ['name', 'file', 'filter', 'Julian_Date', 'BJD_TDB', 'mag', 'mag_error',
                  'mag_inst', 'mag_inst_error', 'zmag', 'zmag_error', 'zp_source', 'flux', 'flux_error',
                  'background', 'x', 'y', 'ra', 'dec', 'fwhm', 'ap_r', 'an_inner', 'an_outer',
                  'exptime', 'gain', 'saturated', 'note']


###################################
### Photometry Performing Class ###
###################################

class PhotometryPipeline:
    """
    Absolute aperture photometry of a list of sources, each in its own image(s).
    """
    def __init__(self,
                 aperture_radius: float = 8,
                 annulus_inner: float = 15,
                 annulus_outer: float = 25,
                 aperture_fwhm: float = 1.25,
                 aperture_min: float = 4,
                 gain: float = None,
                 rdnoise: float = 2.8,
                 zmag_key: str = 'ZMAG',
                 zmagerr_key: str = 'ZMAGERR',
                 sat_limit: float = 60000,
                 generic_zp: dict = GENERIC_ZP,
                 generic_zp_err: float = GENERIC_ZP_ERR):
        self.ap_radius = aperture_radius     # fixed aperture, used if the FWHM can't be measured
        self.ap_fwhm = aperture_fwhm         # aperture = aperture_fwhm x FWHM ...
        self.ap_min = aperture_min           # ... but at least aperture_min px
        self.an_inner = annulus_inner
        self.an_outer = annulus_outer
        self.gain = gain
        self.rdnoise = rdnoise
        self.zmag_key = zmag_key
        self.zmagerr_key = zmagerr_key
        self.sat_limit = sat_limit
        self.generic_zp = generic_zp or {}
        self.generic_zp_err = generic_zp_err
        self._simbad_cache = {}
        # {name used for the source: name to ask SIMBAD}, for sources whose display name
        # isn't one SIMBAD knows (e.g. {'Gaia23erf': 'AT 2023xyz'}); others are looked up as named
        self.simbad_names = {}
        '''Each source uses aperture = max(aperture_min, aperture_fwhm x FWHM),
        annulus max(annulus_inner, 3*FWHM) to max(annulus_outer, inner + 5), as in
        PhotStars; aperture_radius is used if the FWHM can't be measured.
        GAIN: if None, each image uses 4*EGAIN from its own header (2x2 binning).
        generic_zp: {filter: zero point} used when a header has no ZMAG
        (None or {} = never use a generic zero point).
        '''

    def _read_header(self, fname):
        try:
            hdr = fits.getheader(fname, ext=1)
        except Exception:
            hdr = fits.getheader(fname, ext=0)
        return hdr

    def _gain(self, hdr):
        if self.gain is not None:
            return self.gain
        return 4 * hdr.get('EGAIN', 1)

    @staticmethod
    def _band(filt):
        """Header FILTER value -> short band name: "Sloan g'", 'gp', 'g' -> 'g'."""
        if filt is None:
            return None
        b = str(filt).strip().lower()
        for junk in ('sloan', 'sdss', 'prime', "'", '-', '_', ' '):
            b = b.replace(junk, '')
        if len(b) == 2 and b[1] == 'p':
            b = b[0]
        return b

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

    def find_fwhm(self, image, positions, size=30):
        """
        Computes approximate FWHM of stars by:
        1) subtracting a clipped background
        2) building a 1-D radial profile in a few bins
        3) finding the radius where profile crosses half-max
        """
        data = fits.getdata(image).astype(float)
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

    def _expand(self, sources):
        """[(name, file_or_wildcard[, ra, dec]), ...] -> [(name, file, ra, dec), ...]"""
        rows = []
        for entry in sources:
            if isinstance(entry, str) or len(entry) not in (2, 4):
                raise ValueError("Each source must be (name, file) or (name, file, ra, dec); "
                                 f"got {entry!r}")
            name, pattern = entry[0], os.path.expanduser(str(entry[1]))
            ra, dec = (entry[2], entry[3]) if len(entry) == 4 else (None, None)
            files = sorted(glob.glob(pattern))
            if not files and os.path.exists(pattern):
                files = [pattern]
            if not files:
                once(f"{name}: no images match {pattern}")
                continue
            rows += [(name, f, ra, dec) for f in files]
        return rows

    def _source_coord(self, name, ra, dec, obstime):
        """Source position at the time of the observation."""
        if ra is not None and dec is not None:
            return SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg, frame='icrs')
        if name not in self._simbad_cache:
            lookup = self.simbad_names.get(name, name)
            result = mirror_fallback.simbad_object(lookup)
            if result is None:
                raise ValueError(f"couldn't find '{lookup}' by name (SIMBAD and other catalogues); give RA and Dec instead")
            self._simbad_cache[name] = result
        result = self._simbad_cache[name]
        ra0, dec0 = float(result['ra'][0]), float(result['dec'][0])
        pmra, pmdec = result['pmra'][0], result['pmdec'][0]
        if np.ma.is_masked(pmra) or np.ma.is_masked(pmdec):
            return SkyCoord(ra=ra0 * u.deg, dec=dec0 * u.deg, frame='icrs')
        target = SkyCoord(
            ra=ra0 * u.deg,
            dec=dec0 * u.deg,
            pm_ra_cosdec=float(pmra) * u.mas / u.yr,
            pm_dec=float(pmdec) * u.mas / u.yr,
            obstime=Time('J2000.0'),
            frame='icrs'
        )
        return target.apply_space_motion(new_obstime=obstime)

    def _measure(self, name, im, ra, dec, HJD=False, display_apertures=False):
        """Photometry of one source in one image; returns one results row."""
        notes = []
        row = {'name': name, 'file': im}
        data = fits.getdata(im)
        hdr = self._read_header(im)
        exptime = float(hdr['EXPTIME'])
        t_mid = self._mid_time(hdr)   # true mid-exposure (pyscope DATE-OBS/JD = end of readout)
        gain = self._gain(hdr)
        row.update({'filter': hdr.get('FILTER'), 'Julian_Date': t_mid.jd,
                    'exptime': exptime, 'gain': gain})

        src = self._source_coord(name, ra, dec, t_mid)
        row['ra'], row['dec'] = src.ra.deg, src.dec.deg
        if HJD:
            row['BJD_TDB'] = self._bjd_tdb(hdr, src)

        # WCS check
        try:
            wcs = WCS(hdr)
            if not wcs.has_celestial:
                raise ValueError("No celestial WCS")
            x, y = wcs.all_world2pix(src.ra.deg, src.dec.deg, 0)
            x, y = float(x), float(y)
            if not (np.isfinite(x) and np.isfinite(y)):
                raise ValueError("NaN pixel coordinates")
        except Exception:
            row['note'] = 'WCS failure'
            return row
        ny, nx = data.shape
        if not (0 <= x < nx and 0 <= y < ny):
            row.update({'x': x, 'y': y, 'note': 'source is off the image'})
            return row

        # Aperture from the FWHM of this source: aperture_fwhm x FWHM, at least aperture_min
        fwhm = self.find_fwhm(im, positions=[(x, y)], size=30)
        if len(fwhm):
            medianfwhm = float(np.median(fwhm))
            ap_r = int(round(max(self.ap_min, self.ap_fwhm * medianfwhm)))
            an_i = int(round(max(self.an_inner, medianfwhm * 3)))
            an_o = int(round(max(self.an_outer, an_i + 5)))
        else:
            medianfwhm = np.nan
            ap_r, an_i, an_o = self.ap_radius, self.an_inner, self.an_outer
            notes.append('FWHM failed, fixed aperture used')
        if ap_r > 20:
            once(f"Warning: aperture radius {ap_r} is larger than 20 pixels. Check the image {im}.")
        row.update({'fwhm': medianfwhm, 'ap_r': ap_r, 'an_inner': an_i, 'an_outer': an_o})

        sigclip = SigmaClip(sigma=3., maxiters=10)
        ap = CircularAperture((x, y), r=ap_r)
        an = CircularAnnulus((x, y), r_in=an_i, r_out=an_o)

        # Saturation check
        mask = ap.to_mask(method='center')
        cutout = mask.cutout(data)
        saturated = bool(cutout is not None and np.any(cutout[mask.data.astype(bool)] > self.sat_limit))
        row['saturated'] = saturated
        if saturated:
            print(f"Saturated pixel found for {name} in {im}!")
            notes.append('saturated')

        bkg_stats = ApertureStats(data, an, sigma_clip=sigclip)
        ap_stats = ApertureStats(data, ap)

        # Recentroid the aperture
        if bkg_stats.median > ap_stats.mean:
            detail("Background too high, recentroiding")
            an = CircularAnnulus((x, y), r_in=an_i + 10, r_out=an_o + 10)
            bkg_stats = ApertureStats(data, an, sigma_clip=sigclip)
        sub = data - bkg_stats.median
        x0, y0 = x, y
        try:
            xc, yc = centroid_sources(sub, x, y, box_size=(25, 25), centroid_func=centroid_2dg)
            x, y = float(np.ravel(xc)[0]), float(np.ravel(yc)[0])
            if np.isnan(x) or np.isnan(y):
                raise ValueError
        except Exception:
            detail(f"  → centroid failed for {name} on image {im}, trying again")
            x, y = x0, y0
            ap_stats = ApertureStats(data, ap, local_bkg=bkg_stats.median)
            x, y = float(ap_stats.centroid[0]), float(ap_stats.centroid[1])
        row['x'], row['y'] = x, y

        aperture = CircularAperture((x, y), r=ap_r)
        annulus_aperture = CircularAnnulus((x, y), r_in=an_i, r_out=an_o)

        # Aperture photometry
        phot_table = aperture_photometry(data, aperture)
        bkgstats = ApertureStats(data, annulus_aperture, sigma_clip=sigclip)

        # Background in the annulus
        bkg_mean = bkgstats.mean
        bkg_sum = bkg_mean * aperture.area

        # Subtract the pedestal from the background for the error calculation
        pedestal = hdr.get('PEDESTAL', 0)
        bkg_mean_nopedestal = bkg_mean - pedestal
        bkg_sum_nopedestal = bkg_mean_nopedestal * aperture.area

        # Background-subtracted source counts (e-)
        source_sum = phot_table['aperture_sum'][0] * gain - bkg_sum * gain

        # Error (Poisson noise + background noise + read noise)
        error = np.sqrt((phot_table['aperture_sum'][0] - pedestal * aperture.area) * gain
                        + (aperture.area / annulus_aperture.area) * bkg_sum_nopedestal * gain
                        + aperture.area * self.rdnoise**2
                        + aperture.area**2 / annulus_aperture.area * self.rdnoise**2)
        row.update({'flux': source_sum, 'flux_error': error, 'background': bkg_sum})

        if source_sum < 0:
            detail(f"  {name}, pos=({x:.1f},{y:.1f}), "
                   f"ap_sum={phot_table['aperture_sum'][0]:.1f}, "
                   f"bkg_mean={bkg_mean:.1f}, bkg_sum={bkg_sum:.1f}, gain={gain}")
            notes.append('negative flux')
        else:
            mag_inst = -2.5 * np.log10(source_sum / exptime)
            mag_inst_err = 1.0857 * error / source_sum
            row.update({'mag_inst': mag_inst, 'mag_inst_error': mag_inst_err})
            zpmag, zpmag_err = hdr.get(self.zmag_key), hdr.get(self.zmagerr_key)
            zp_source = 'header'
            if zpmag is None or zpmag_err is None:
                band = self._band(hdr.get('FILTER'))
                if band in self.generic_zp:
                    zpmag, zpmag_err = self.generic_zp[band], self.generic_zp_err
                    zp_source = 'generic'
                    notes.append('generic zero point (rough)')
            if zpmag is None or zpmag_err is None:
                detail(f"No zero point for {im}: no {self.zmag_key}/{self.zmagerr_key} in header "
                       f"and no generic zero point for filter {hdr.get('FILTER')!r}")
                notes.append(f'no {self.zmag_key} in header and no generic zero point for this filter')
            else:
                row.update({'zmag': zpmag, 'zmag_error': zpmag_err, 'zp_source': zp_source,
                            'mag': mag_inst + zpmag,
                            'mag_error': np.sqrt(mag_inst_err**2 + zpmag_err**2)})

        # Optionally show the source with its aperture and annulus
        if display_apertures:
            half = int(an_o + 20)
            xi, yi = int(round(x)), int(round(y))
            ylo, xlo = max(yi - half, 0), max(xi - half, 0)
            stamp = data[ylo:yi + half + 1, xlo:xi + half + 1]
            norm = ImageNormalize(stamp, interval=ZScaleInterval())
            plt.figure(figsize=(4, 4))
            plt.imshow(stamp, origin='lower', cmap='viridis', norm=norm)
            CircularAperture((x - xlo, y - ylo), r=ap_r).plot(color='blue', lw=1.5)
            CircularAnnulus((x - xlo, y - ylo), r_in=an_i, r_out=an_o).plot(color='red', lw=1.5)
            plt.title(f"{name}\n{os.path.basename(im)}", fontsize=9)
            plt.show()

        row['note'] = '; '.join(notes)
        return row

    def run(self, sources, save=None, HJD=False, display_apertures=False):
        """
        sources: list of (name, file_or_wildcard) or (name, file_or_wildcard, ra_deg, dec_deg)
        save:    path of a CSV to write the results to (None = don't save)
        HJD:     also compute BJD_TDB at mid-exposure (column BJD_TDB)
        Returns a DataFrame with one row per source-image pair.
        """
        all_results = []
        for name, im, ra, dec in self._expand(sources):
            try:
                row = self._measure(name, im, ra, dec, HJD=HJD, display_apertures=display_apertures)
            except Exception as e:
                row = {'name': name, 'file': im, 'note': f'error: {e}'}
            mag = row.get('mag', np.nan)
            if mag is not None and np.isfinite(mag):
                detail(f"{name}  {os.path.basename(im)}  {row.get('filter')}: "
                       f"{mag:.3f} ± {row['mag_error']:.3f}")
            else:
                detail(f"{name}  {os.path.basename(im)}: no magnitude ({row.get('note', '')})")
            all_results.append(row)

        results_df = pd.DataFrame(all_results)
        cols = [c for c in RESULT_COLUMNS if c in results_df.columns]
        results_df = results_df[cols + [c for c in results_df.columns if c not in cols]]
        if save:
            results_df.to_csv(save, index=False)
            detail('Results saved to', save)
        return results_df


##################################
### Light Curve Plotting Class ###
##################################

class LightCurvePlotter:

    @staticmethod
    def plot_absolute(
        results,
        sources=None,
        phase: bool = False,
        period: float = None,
        phase_zero: float = None,
        time_col: str = 'Julian_Date',
        save_path: str = None
    ):
        """
        Apparent magnitude against time (or phase) for each source, all filters
        on one plot. results: the DataFrame from PhotometryPipeline.run, or the
        path of its saved CSV. sources: names to plot (default: all).
        """
        df = pd.read_csv(results) if isinstance(results, str) else results
        if 'mag' not in df.columns:
            print('No magnitudes in the results; nothing to plot.')
            return
        df = df.dropna(subset=['mag', 'mag_error', time_col])
        names = sources if sources is not None else list(dict.fromkeys(df['name']))
        colors = {'g': 'green', 'r': 'red', 'i': 'purple'}

        # If phase-fold requested without all params, disable it
        if phase and (period is None or phase_zero is None):
            print("phase=True but missing period/phase_zero; plotting un-folded.")
            phase = False
        xlabel = 'Phase' if phase else time_col.replace('_', ' ')

        for name in names:
            d = df[df['name'] == name]
            if d.empty:
                print(f'No magnitudes for {name}, skipping.')
                continue
            plt.figure(figsize=(8, 5))
            for band, dband in d.groupby(d['filter'].fillna('?')):
                dband = dband.copy()
                if phase:
                    dband['x'] = ((dband[time_col] - phase_zero) / period) % 1
                else:
                    dband['x'] = dband[time_col]
                dband = dband.sort_values('x')
                color = colors.get(band, None)
                plt.scatter(dband['x'], dband['mag'], label=band, color=color, alpha=0.8)
                plt.errorbar(dband['x'], dband['mag'], yerr=dband['mag_error'],
                             fmt='none', ecolor=color, alpha=0.6)
            plt.xlabel(xlabel)
            plt.ylabel('Apparent Magnitude')
            plt.gca().invert_yaxis()
            plt.title(name)
            plt.legend(title="Filter")
            plt.tight_layout()
            if save_path:
                plt.savefig(os.path.join(save_path, name.replace(' ', '_') + '_absolute.png'))
            plt.show()
