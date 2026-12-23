#!/usr/bin/env python3
"""
quickphot (terminal version): quick absolute photometry of a night's stars.

Go to a folder of reduced images and type

    quickphot

It asks for the date of the observations (YYYY-MM-DD, as in the file names) and
the stars (comma-separated; press Enter for the MCV list below), finds every
image of each star from that date in this folder and its subfolders, does the
photometry, prints the results and saves them to quickphot_<date>.csv here.

You can also give the answers on the command line:

    quickphot 2026-10-03
    quickphot 2026-10-03 "EQ Cet, AR UMa"
    quickphot 2026-10-03 "EQ Cet, AR UMa" --out /some/folder/
    quickphot 2026-10-03 "EQ Cet, Gaia23erf=AT 2023xyz"

A star written as  display name=SIMBAD name  is found in the file names and
labelled in the results by the display name, and looked up in SIMBAD by the
other (for targets whose usual name SIMBAD doesn't know).

Uses the photometry in ../photplotlib.py (quickphot): no comparison stars, no
aperture correction, nothing written to the images; the zero point comes from
each image's header (ZMAG) or, if it has none, a rough generic one.
"""
import argparse
import datetime
import os
import re
import sys
import warnings

warnings.filterwarnings('ignore')

# Use quickphot's photometry code (one folder up), so there is only one copy of it
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import quietlog   # noqa: E402

# ---- Settings (same as quickphot_preceptors.ipynb) ----
DEFAULT_STARS = ['EQ Cet', 'FL Cet', 'EU UMa', 'AR UMa', '1RXS_J0528+28', 'ST LMi', 'YY Sex',
                 'V379 Vir', 'AP CrB', 'GG Leo', 'AN UMa', 'V519 Ser', 'QQ Vul']
RDNOISE = 1.7
GAIN = 1.76          # None = 4*EGAIN from each image header
AP_FWHM = 1.25       # aperture radius = AP_FWHM x FWHM of each source ...
AP_MIN = 4           # ... but at least AP_MIN px
AP_R = 8             # fixed aperture (px), used if the FWHM can't be measured
AN_I = 15            # sky annulus at least AN_I-AN_O px (inner edge also at least 3 x FWHM)
AN_O = 25
ZMAG_KEY = 'ZMAG'
ZMAGERR_KEY = 'ZMAGERR'
GENERIC_ZP = {'g': 22.85, 'r': 22.2, 'i': 21.15}   # used only when a header has no ZMAG
GENERIC_ZP_ERR = 0.3
IMAGE_ENDINGS = ('.fts.fz', '.fits.fz', '.fit.fz', '.fts', '.fits', '.fit')

SHOW_COLUMNS = ['name', 'filter', 'Julian_Date', 'mag', 'mag_error', 'zp_source', 'note']


def ask_date(given=None):
    while True:
        text = given if given is not None else input('Date of observation (YYYY-MM-DD): ').strip()
        given = None
        try:
            datetime.date.fromisoformat(text)
            return text
        except ValueError:
            print(f"  '{text}' isn't a date like 2026-10-03, try again")


def ask_stars(given=None):
    """Star names; one written 'display name=SIMBAD name' comes back as that pair.
    Returns [(display name, SIMBAD name), ...]."""
    text = given if given is not None else input(
        'Stars, comma-separated (press Enter for the MCV list): ').strip()
    if not text:
        print('  Using the MCV list: ' + ', '.join(DEFAULT_STARS))
        return [(s, s) for s in DEFAULT_STARS]
    stars = []
    for s in text.split(','):
        if not s.strip():
            continue
        shown, _, lookup = s.partition('=')
        shown, lookup = shown.strip(), lookup.strip()
        stars.append((shown, lookup or shown) if shown else (lookup, lookup))
    return stars


def find_images(folder, date):
    """All images in folder and its subfolders whose name contains the date."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for f in files:
            if f.lower().endswith(IMAGE_ENDINGS) and date in f:
                found.append(os.path.join(root, f))
    return sorted(found)


def images_of(star, images):
    """Images whose file name contains the star's name (spaces as _ , any case)."""
    key = re.sub(r'\s+', '_', star.strip()).lower()
    return [im for im in images if key in os.path.basename(im).lower()]


def main():
    parser = argparse.ArgumentParser(
        description='Quick absolute photometry of a night\'s stars, from the images in this folder.')
    parser.add_argument('date', nargs='?', help='date of the observations, YYYY-MM-DD (as in the file names)')
    parser.add_argument('stars', nargs='?', help='comma-separated star names, e.g. "EQ Cet, AR UMa"; '
                                                 'write "Gaia23erf=AT 2023xyz" to show and find files by '
                                                 'the first name but look up the second in SIMBAD')
    parser.add_argument('--out', default='.', help='folder for the results CSV (default: this folder)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='print every step (default: results and warnings; everything is in '
                             'quickphot_<date>_log.txt next to the results either way)')
    args = parser.parse_args()

    folder = os.getcwd()
    print(f'quickphot in {folder}')
    date = ask_date(args.date)
    stars = ask_stars(args.stars)
    quietlog.start('quickphot', args.verbose, f'quickphot {date} "{", ".join(a if a == b else a + "=" + b for a, b in stars)}"'
                   + f' --out {args.out}   (in {folder})')

    images = find_images(folder, date)
    sources, missing, simbad_names = [], [], {}
    for star, lookup in stars:
        # files under the display name; failing that, under the SIMBAD name
        ims = images_of(star, images) or (images_of(lookup, images) if lookup != star else [])
        if ims:
            print(f'  {star}: {len(ims)} image(s)' + (f' (SIMBAD: {lookup})' if lookup != star else ''))
            sources += [(star, im) for im in ims]
            if lookup != star:
                simbad_names[star] = lookup
        else:
            missing.append(star)
    if missing:
        print('  No images from ' + date + ' for: ' + ', '.join(missing))
    if not sources:
        print(f'Nothing to do: no images of these stars with {date} in the file name here.')
        return 1

    out_dir = os.path.abspath(os.path.expanduser(args.out))
    quietlog.log_to(os.path.join(out_dir, f'quickphot_{date}_log.txt'))
    print('\nDoing the photometry...')
    from photplotlib import PhotometryPipeline   # imported here so the questions come up quickly
    pipe = PhotometryPipeline(aperture_radius=AP_R, annulus_inner=AN_I, annulus_outer=AN_O,
                              aperture_fwhm=AP_FWHM, aperture_min=AP_MIN,
                              gain=GAIN, rdnoise=RDNOISE, zmag_key=ZMAG_KEY, zmagerr_key=ZMAGERR_KEY,
                              generic_zp=GENERIC_ZP, generic_zp_err=GENERIC_ZP_ERR)
    pipe.simbad_names = simbad_names
    out_csv = os.path.abspath(os.path.join(os.path.expanduser(args.out), f'quickphot_{date}.csv'))
    results = pipe.run(sources, save=out_csv)

    cols = [c for c in SHOW_COLUMNS if c in results.columns]
    table = results[cols].copy()
    for c, fmt in (('mag', '{:.3f}'), ('mag_error', '{:.3f}'), ('Julian_Date', '{:.5f}')):
        if c in table:
            table[c] = table[c].map(lambda v: fmt.format(v) if v == v else '')
    print('\n' + table.fillna('').to_string(index=False))
    if 'zp_source' in results and (results['zp_source'] == 'generic').any():
        print('\n(zp_source = generic: no ZMAG in the header, rough zero point, good to ~0.3 mag)')
    print(f'\n{len(results)} row(s) in {out_csv}')
    if quietlog.path():
        print(f'Full log: {os.path.basename(quietlog.path())}')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nStopped.')
        sys.exit(1)
