"""Build a shareable xlsx from PhotStars Results_Cal_<filter>.csv files.
Usage: python photstars_to_xlsx.py <folder with CSVs> <output.xlsx>
Re-run on a folder holding all nights to regenerate the full workbook."""
import sys, glob, os, re, pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

if len(sys.argv) != 3:
    sys.exit('Usage: photstars2xlsx <folder with PhotStars results> <output.xlsx>')
src, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
if not os.path.isdir(src):
    sys.exit(f'No such folder: {src}')
rows = []
for f in sorted(glob.glob(os.path.join(src, '**', '*Results_Cal_*.csv'), recursive=True)):
    m = re.search(r'^(.+?)_(\d{4}-\d{2}-\d{2})_?Results_Cal_([^.]+)\.csv$', os.path.basename(f))
    if not m:
        print('skipped (name not <target>_<YYYY-MM-DD>Results_Cal_<filter>.csv):', f); continue
    tgt, night, flt = m.groups()
    d = pd.read_csv(f)
    rows.append(pd.DataFrame({
        'target': tgt, 'night': night, 'filter': flt,
        'JD': d.Julian_Date, 'mag': d.target_mag, 'mag_err': d.target_mag_error,
        'norm_rel_flux': d.norm_target_rel_flux, 'norm_rel_flux_err': d.norm_target_rel_flux_error,
        'source_file': d.file.map(os.path.basename)}))
if not rows:
    found = sorted(glob.glob(os.path.join(src, '**', '*Results*.csv'), recursive=True))
    msg = [f'No calibrated PhotStars results found under {src}',
           '  (looking in it and every subfolder for <target>_<YYYY-MM-DD>Results_Cal_<filter>.csv).']
    if found:
        msg.append('  Results files that are there, but are not calibrated (Results_Cal_) ones:')
        msg += ['    ' + os.path.relpath(f, src) for f in found[:8]]
        msg.append('  Calibrated magnitudes need zero points in the image headers: run calczp --rewrite, then photstars.')
    else:
        msg.append('  No PhotStars results files at all there: check the folder.')
    sys.exit('\n'.join(msg))
lc = pd.concat(rows).sort_values(['target', 'night', 'JD']).reset_index(drop=True)
summ = lc.groupby(['target', 'night', 'filter']).agg(
    n_exp=('JD', 'size'), JD_start=('JD', 'min'), JD_end=('JD', 'max'),
    median_mag=('mag', 'median'), mag_min=('mag', 'min'), mag_max=('mag', 'max')).reset_index()
for c in ['telescope', 'observer', 'plot_link', 'notes']: summ[c] = ''

readme = pd.DataFrame({'About': [
    'PhotStars photometry outputs, shared for collaborators.',
    'Observations: one row per target / night / filter (summary).',
    'Light curves: one row per exposure. mag = calibrated magnitude; norm_rel_flux = target flux relative to comparison stars, normalized.',
    'JD = Julian Date (mid-exposure). Filters vary by telescope (e.g. g r i, or B V R I CV).',
    'Full PhotStars CSVs (with comparison-star data) and plots: see plot_link / shared Drive folder.']})

fmt = {'JD': '0.000000', 'JD_start': '0.000000', 'JD_end': '0.000000', 'mag': '0.000', 'mag_err': '0.000',
       'median_mag': '0.000', 'mag_min': '0.000', 'mag_max': '0.000',
       'norm_rel_flux': '0.0000', 'norm_rel_flux_err': '0.0000'}
hdr = PatternFill('solid', fgColor='DDE6F0')
with pd.ExcelWriter(out, engine='openpyxl') as w:
    for name, df in [('README', readme), ('Observations', summ), ('Light curves', lc)]:
        df.to_excel(w, sheet_name=name, index=False)
        ws = w.sheets[name]
        ws.freeze_panes = 'A2'
        for j, col in enumerate(df.columns, 1):
            L = get_column_letter(j)
            ws[f'{L}1'].font = Font(bold=True); ws[f'{L}1'].fill = hdr
            width = max(len(str(col)), *(len(str(v)) for v in df[col].head(200))) + 2
            ws.column_dimensions[L].width = min(width, 110 if name == 'README' else 60)
            if col in fmt:
                for r in range(2, len(df) + 2): ws[f'{L}{r}'].number_format = fmt[col]
        if name != 'README': ws.auto_filter.ref = ws.dimensions
print(f'{len(summ)} summary rows, {len(lc)} exposures -> {out}')
