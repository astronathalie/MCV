# quickphot_term

Terminal version of quickphot (same idea as `quickphot_preceptors.ipynb`).
Go to a folder of reduced images and type `quickphot`:

1. it asks for the date of the observations (YYYY-MM-DD, as in the file names),
2. it asks for the stars, comma-separated (press Enter for the MCV list),
3. it finds every image of each star from that date in the folder and its subfolders,
4. does the photometry and prints the results,
5. saves them to `quickphot_<date>.csv` in the folder.

The answers can also go on the command line:

    quickphot 2026-10-03
    quickphot 2026-10-03 "EQ Cet, AR UMa"
    quickphot 2026-10-03 "EQ Cet, AR UMa" --out "/path/to/output/folder/"

Images are matched by file name: the star's name with spaces as underscores
(any case) and the date, e.g. `..._EQ_Cet_g_10s_2026-10-03T03-12-44_calibrated.fts.fz`.

Settings (gain, read noise, apertures, zero-point keywords, the generic zero
points and the default star list) are at the top of `quickphot_term.py`.
The photometry itself is quickphot's `../photplotlib.py`.

## Setup (once)

Add this line to `~/.zshrc`, then open a new terminal window:

    alias quickphot="$HOME/Code/PhotStars/quickphot/quickphot_term/quickphot"

It runs with the `python3` your terminal finds. If your astropy/photutils are in
a particular environment (e.g. conda), either activate it first or add

    export QUICKPHOT_PYTHON=/path/to/that/python

to `~/.zshrc` as well.
