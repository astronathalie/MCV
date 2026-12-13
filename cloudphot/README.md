# cloudphot

Was it cloudy? A four-panel diagnostic plot from a PhotStars Results CSV
(`<star>_<date>Results_<filter>.csv`), against UT:

1. **Transparency**: the comparison stars' combined flux relative to the clearest
   20% of frames (1 = as clear as the best frames).
2. **Sky background** (median over the apertures' sky annuli).
3. **Comparison-star scatter**: how much the comparison stars disagree with each other (%).
4. **The target's** normalised relative flux.

Frames below 90% transparency are shaded grey in every panel. Clouds show up as
the transparency dropping while the sky gets *brighter* and the comparison stars
start to disagree; twilight or the Moon brighten the sky without dimming the stars.
It also prints how many frames were cloudy and the sky-vs-transparency correlation.

## Use

    cloudphot PB_7412_2026-11-29Results_g.csv
    cloudphot photstars_*/*Results_[gri].csv --threshold 0.85
    cloudphot Results_g.csv --out /some/folder/ --show

The plot is saved next to each CSV as `<name>_cloud_diagnostic.png` (or in `--out`).

From Python or a notebook:

    import sys; sys.path.insert(0, '/Users/nhaurber/Code/PhotStars/cloudphot')
    from cloudphot import cloud_plot
    cloud_plot('PB_7412_2026-11-29Results_g.csv', show=True)

## Setup (once)

Add to `~/.zshrc`, then open a new terminal:

    alias cloudphot="$HOME/Code/PhotStars/cloudphot/cloudphot"
