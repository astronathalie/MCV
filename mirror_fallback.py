"""
Every SIMBAD and VizieR query tries the regular CDS servers first, then the
Harvard (CfA) mirrors, then the South African (IDIA) mirrors. It moves to the
next server only when the current one can't be reached or returns a server
error.

Import this module before running any SIMBAD/VizieR query:

    import mirror_fallback  # noqa: F401

Once a server fails and another one works, the rest of the session goes straight
to the one that worked (it still falls back if that one fails later), so a CDS
outage costs one timeout per session, not one per query. A query that comes back
empty from EVERY server (e.g. no known variables in the field) is a real answer
and doesn't move you off a server.

To start at a particular server (e.g. you know CDS is down):
    terminal:  PHOTSTARS_MIRROR=harvard photstars ...      (cds, harvard or za)
    notebook:  import mirror_fallback; mirror_fallback.use_mirror('harvard')
mirror_fallback.use_mirror('cds') goes back to the normal order.

simbad_object(name) finds a target by name, in other catalogues too if SIMBAD can't; see below.
"""
import functools
import inspect
import os
import re

import numpy as np

from quietlog import detail
import requests
from astroquery.simbad import conf as _simbad_conf, Simbad as _Simbad
from astroquery.vizier import Vizier as _Vizier
from astroquery.utils import class_or_instance

SIMBAD_SERVERS = ["simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za"]
VIZIER_SERVERS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.idia.ac.za"]

_errors = [requests.exceptions.RequestException, ConnectionError, TimeoutError]
try:
    # DALAccessError is the parent of every pyvo server error: DALServiceError,
    # DALFormatError, and DALQueryError (e.g. SIMBAD's "TAP service too busy")
    from pyvo.dal.exceptions import DALAccessError
    _errors.append(DALAccessError)
except ImportError:
    pass
SERVER_ERRORS = tuple(_errors)

# How long to wait for a name lookup (s). astroquery gives SIMBAD requests no limit at all, so
# a server that takes the connection and then says nothing would hang the program.
CONNECT_TIMEOUT = 5      # to reach the server
ANSWER_TIMEOUT = 15      # for it to answer (a working SIMBAD takes a second or two)


class _Impatient(requests.adapters.HTTPAdapter):
    """Gives every request of a session the limits above, unless it asked for shorter ones."""

    def send(self, request, timeout=None, **kwargs):
        connect, answer = timeout if isinstance(timeout, tuple) else (timeout, timeout)
        timeout = (min(connect or CONNECT_TIMEOUT, CONNECT_TIMEOUT), min(answer or ANSWER_TIMEOUT, ANSWER_TIMEOUT))
        return super().send(request, timeout=timeout, **kwargs)

# Which server each service starts at (index into its list); moved when one fails
# and another works, or by use_mirror / PHOTSTARS_MIRROR.
_start = {"SIMBAD": 0, "VizieR": 0}
_MIRROR_NAMES = {"cds": 0, "harvard": 1, "cfa": 1, "h": 1, "za": 2, "idia": 2, "southafrica": 2}


def _num(v):
    try:
        return np.nan if np.ma.is_masked(v) else float(v)
    except (TypeError, ValueError):
        return np.nan


def _gaia_dr3_object(source_id):
    """Position (epoch J2000, like SIMBAD's) and proper motion of a Gaia DR3 source, from
    the Gaia DR3 catalogue on VizieR (with the VizieR mirrors as fallback); None if not found."""
    from astropy.table import Table
    v = _Vizier(columns=['Source', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE'], row_limit=5)
    res = v.query_constraints(catalog='I/355/gaiadr3', Source=str(source_id))
    if not res or len(res[0]) == 0:
        return None
    t = res[0]
    ids = [str(x) for x in t['Source']]
    row = t[ids.index(str(source_id))] if str(source_id) in ids else t[0]
    ra, dec = _num(row['RA_ICRS']), _num(row['DE_ICRS'])
    pmra, pmdec = _num(row['pmRA']), _num(row['pmDE'])
    if np.isfinite(pmra) and np.isfinite(pmdec):     # Gaia DR3 positions are for 2016.0: back to 2000.0
        dt = 2000.0 - 2016.0
        dec2000 = dec + pmdec * dt / 3.6e6
        ra2000 = ra + pmra * dt / 3.6e6 / np.cos(np.radians(0.5 * (dec + dec2000)))
        ra, dec = ra2000 % 360.0, dec2000
    return Table({'main_id': [f'Gaia DR3 {source_id}'], 'ra': [ra], 'dec': [dec],
                  'pmra': [pmra if np.isfinite(pmra) else 0.0],
                  'pmdec': [pmdec if np.isfinite(pmdec) else 0.0]})


def _ask_simbad(name):
    """SIMBAD position and proper motion of an object, as a one-row table with columns
    main_id, ra, dec (deg, epoch J2000) and pmra, pmdec (mas/yr; 0 where none is known),
    or None if the name isn't known.

    Works on every SIMBAD mirror: it does a plain query_object, then fetches the proper
    motion with a simple query on the basic table. Simbad.add_votable_fields is not used,
    because it first asks the server to list its tables, which the Harvard mirror refuses.
    A name 'Gaia DR3 <number>' is looked up in the Gaia DR3 catalogue itself (VizieR) first,
    which also works when SIMBAD is down or a mirror doesn't know the name."""
    from astropy.table import Table
    num = _num

    m = re.match(r'^\s*gaia\s*dr3\s*(\d+)\s*$', str(name), re.IGNORECASE)
    if m:
        try:
            g = _gaia_dr3_object(m.group(1))
            if g is not None:
                print(f"[mirror_fallback] {name}: position and proper motion from the Gaia DR3 catalogue")
                return g
        except Exception as err:
            print(f"[mirror_fallback] {name}: Gaia DR3 lookup failed ({type(err).__name__}); trying SIMBAD")

    r = _Simbad.query_object(name)
    if r is None or len(r) == 0:
        return None
    cols = {c.lower(): c for c in r.colnames}
    ra, dec = num(r[cols['ra']][0]), num(r[cols['dec']][0])
    main_id = str(r[cols['main_id']][0]) if 'main_id' in cols else str(name)
    if 'pmra' in cols and 'pmdec' in cols:          # already there (e.g. fields added elsewhere)
        pmra, pmdec = num(r[cols['pmra']][0]), num(r[cols['pmdec']][0])
    else:
        pmra = pmdec = np.nan
        try:
            t = _Simbad.query_tap("SELECT pmra, pmdec FROM basic WHERE main_id = '{}'"
                                  .format(main_id.replace("'", "''")))
            if t is not None and len(t):
                tc = {c.lower(): c for c in t.colnames}
                pmra, pmdec = num(t[tc['pmra']][0]), num(t[tc['pmdec']][0])
        except Exception as err:
            print(f"[mirror_fallback] SIMBAD: no proper motion for {main_id} ({type(err).__name__}); "
                  f"using its catalogue position as is")
    return Table({'main_id': [main_id], 'ra': [ra], 'dec': [dec],
                  'pmra': [pmra if np.isfinite(pmra) else 0.0],
                  'pmdec': [pmdec if np.isfinite(pmdec) else 0.0]})


# ------------------------------------------------------------ targets by name
# SIMBAD first; if it's down or doesn't know the name, other places that do. Every
# target found is remembered in TARGETS_FILE, so the next run needs no server at all.
TARGETS_FILE = os.path.join(os.path.expanduser('~'), '.photstars_targets.csv')
_TARGET_COLS = ['key', 'name', 'ra', 'dec', 'pmra', 'pmdec', 'source', 'date']
_simbad_down = False        # set when every SIMBAD server failed: not asked again this session

_CONSTELLATIONS = {c.lower(): c for c in (
    'And Ant Aps Aql Aqr Ara Ari Aur Boo CMa CMi CVn Cae Cam Cap Car Cas Cen Cep Cet Cha Cir Cnc Col Com '
    'CrA CrB Crt Cru Crv Cyg Del Dor Dra Equ Eri For Gem Gru Her Hor Hya Hyi Ind LMi Lac Leo Lep Lib Lup '
    'Lyn Lyr Men Mic Mon Mus Nor Oct Oph Ori Pav Peg Per Phe Pic PsA Psc Pup Pyx Ret Scl Sco Sct Ser Sex '
    'Sge Sgr Tau Tel TrA Tri Tuc UMa UMi Vel Vir Vol Vul').split()}


def _key(name):
    """A name with case, spaces and underscores ignored."""
    return re.sub(r'[\s_]+', '', str(name)).lower()


def _row(name, ra, dec, pmra=0.0, pmdec=0.0):
    from astropy.table import Table
    return Table({'main_id': [str(name)], 'ra': [float(ra)], 'dec': [float(dec)],
                  'pmra': [float(pmra)], 'pmdec': [float(pmdec)]})


def _remembered():
    """{key: row} from TARGETS_FILE ({} if there is none or it can't be read)."""
    import csv
    try:
        with open(TARGETS_FILE, newline='', encoding='utf-8') as f:
            rows = {}
            for r in csv.DictReader(f):
                try:
                    ok = all(np.isfinite(float(r[c])) for c in ('ra', 'dec', 'pmra', 'pmdec'))
                except (KeyError, TypeError, ValueError):
                    ok = False
                if ok and r.get('key'):
                    rows[r['key']] = r
            return rows
    except (OSError, UnicodeDecodeError, csv.Error):
        return {}


def remember(name, ra, dec, pmra=0.0, pmdec=0.0, source=''):
    """Keep a target's position (deg, epoch J2000; proper motion in mas/yr) for later runs."""
    import csv
    import datetime
    rows = _remembered()
    rows[_key(name)] = {'key': _key(name), 'name': str(name), 'ra': f'{float(ra):.7f}', 'dec': f'{float(dec):.7f}',
                        'pmra': f'{float(pmra):.3f}', 'pmdec': f'{float(pmdec):.3f}', 'source': source,
                        'date': datetime.date.today().isoformat()}
    try:
        tmp = TARGETS_FILE + '.new'
        with open(tmp, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, _TARGET_COLS, extrasaction='ignore')
            w.writeheader()
            w.writerows(rows.values())
        os.replace(tmp, TARGETS_FILE)
    except OSError as err:
        print(f"[targets] couldn't save {name} in {TARGETS_FILE} ({err})")


def _variable_star_names(name):
    """The name as given, and as VSX and the CV catalogue write it: 'ar uma' -> 'AR UMa',
    'V379 Vir' -> 'V0379 Vir' (VizieR minds capitals and zeros)."""
    name = ' '.join(str(name).replace('_', ' ').split())
    out = [name]
    m = re.match(r'^([A-Za-z]{1,2}|[Vv]\d{3,5}) ([A-Za-z]{3})$', name)
    if m and m.group(2).lower() in _CONSTELLATIONS:
        star, con = m.group(1).upper(), _CONSTELLATIONS[m.group(2).lower()]
        names = [f'{star} {con}']
        if star[0] == 'V' and star[1:].isdigit():
            names = [f'V{int(star[1:]):04d} {con}', f'V{int(star[1:])} {con}']
        out = names + [n for n in out if n not in names]
    return out


def _vizier_by_name(catalog, column, names, columns):
    """The first row of a VizieR catalogue whose column is one of names, trying each VizieR
    server (quietly: no rows is the usual answer). None if there is none."""
    failed = 0
    for k in [_start['VizieR']] + [k for k in range(len(VIZIER_SERVERS)) if k != _start['VizieR']]:
        v = _Vizier(columns=columns, row_limit=5)
        v._fallback_running = True       # this loop picks the server
        v.VIZIER_SERVER = VIZIER_SERVERS[k]
        v.TIMEOUT = ANSWER_TIMEOUT
        try:
            for name in names:
                res = v.query_constraints(catalog=catalog, **{column: name})
                for row in (res[0] if not _empty(res) else []):
                    if _key(row[column]) == _key(name):      # VizieR can match more loosely
                        return row
        except Exception:
            failed += 1
            continue
    if failed == len(VIZIER_SERVERS):
        raise ConnectionError('no VizieR server answered')
    return None


def _from_vsx(name):
    r = _vizier_by_name('B/vsx/vsx', 'Name', _variable_star_names(name), ['Name', 'RAJ2000', 'DEJ2000'])
    return None if r is None else (float(r['RAJ2000']), float(r['DEJ2000']), 2000.0, 2.0)


def _from_cv_catalogue(name):
    """Ritter & Kolb's catalogue of cataclysmic binaries (B/cb), by name or other name."""
    from astropy.coordinates import SkyCoord
    names = _variable_star_names(name)
    names += [n for n in [f'V{int(m.group(1))} {m.group(2)}' for m in
                          [re.match(r'^V0*(\d+) (\w+)$', x) for x in names] if m] if n not in names]
    for column in ('Name', 'AltName'):
        r = _vizier_by_name('B/cb/cbdata', column, names, ['Name', 'AltName', 'RAJ2000', 'DEJ2000'])
        if r is not None:
            c = SkyCoord(str(r['RAJ2000']), str(r['DEJ2000']), unit=('hourangle', 'deg'))
            return c.ra.deg, c.dec.deg, 2000.0, 3.0
    return None


def _from_gaia_alerts(name):
    """Gaia Photometric Science Alerts (names like Gaia17ceb): the alert's own page, else the full list."""
    m = re.match(r'^gaia(\d\d[a-z]{3,4})$', _key(name))
    if not m:
        return None
    alert = 'Gaia' + m.group(1)
    last = None
    for server in ('https://gsaweb.ast.cam.ac.uk', 'http://gsaweb.ast.cam.ac.uk'):
        try:
            page = requests.get(f'{server}/alerts/alert/{alert}/', timeout=(CONNECT_TIMEOUT, ANSWER_TIMEOUT))
            if page.ok:
                text = re.sub(r'<[^>]+>', ' ', page.text)
                c = re.search(r'Coordinates\D{0,40}?(\d{1,3}\.\d{3,})[\s,]+([+-]?\d{1,2}\.\d{3,})', text)
                if c:
                    return float(c.group(1)), float(c.group(2)), 2000.0 + int(m.group(1)[:2]) + 0.5, 1.0
            full = requests.get(f'{server}/alerts/alerts.csv', timeout=(CONNECT_TIMEOUT, 60))
            full.raise_for_status()
            import csv
            import io
            table = csv.reader(io.StringIO(full.text), skipinitialspace=True)
            head = [h.strip().lstrip('#').strip() for h in next(table)]
            i, j, k = head.index('Name'), head.index('RaDeg'), head.index('DecDeg')
            for r in table:
                if len(r) > max(i, j, k) and r[i].strip().lower() == alert.lower():
                    return float(r[j]), float(r[k]), 2000.0 + int(m.group(1)[:2]) + 0.5, 1.0
            return None
        except (requests.exceptions.RequestException, ValueError, StopIteration) as err:
            last = err
    raise ConnectionError(f'Gaia alerts: {type(last).__name__}')


def _from_name_itself(name):
    """Coordinates written in the name, e.g. SDSS J085336.03+072033.5 (RA to 0.1 s or better;
    shorter ones such as 1RXS J0528+28 aren't precise enough)."""
    m = re.search(r'J(\d\d)(\d\d)(\d\d\.\d+)([+-])(\d\d)(\d\d)(\d\d(?:\.\d+)?)', str(name))
    if not m:
        return None
    h, mi, s, sign, d, am, asec = m.groups()
    ra = 15 * (int(h) + int(mi) / 60 + float(s) / 3600)
    dec = (int(d) + int(am) / 60 + float(asec) / 3600) * (-1 if sign == '-' else 1)
    return (ra, dec, 2000.0, 2.0) if ra < 360 and abs(dec) <= 90 else None


def _from_sesame(name):
    """CDS's Sesame name resolver (NED and VizieR as well as SIMBAD), at CDS or Harvard."""
    from astropy.coordinates.name_resolve import NameResolveError, get_icrs_coordinates
    try:
        c = get_icrs_coordinates(' '.join(str(name).replace('_', ' ').split()))
    except NameResolveError:
        return None
    return c.ra.deg, c.dec.deg, 2000.0, 2.0


def _with_gaia_motion(ra, dec, epoch, radius):
    """Match a catalogue position (at epoch) to Gaia DR3 within radius arcsec, for an accurate
    position and the proper motion these catalogues lack. Returns (ra, dec at J2000, pmra,
    pmdec, note); the position as it was if there isn't exactly one Gaia star there."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    same = (ra, dec, 0.0, 0.0)
    try:
        v = _Vizier(columns=['Source', 'RA_ICRS', 'DE_ICRS', 'pmRA', 'pmDE'], row_limit=50)
        res = v.query_region(SkyCoord(ra, dec, unit='deg'), radius=(radius + 8) * u.arcsec, catalog='I/355/gaiadr3')
    except Exception as err:
        return same + (f'no proper motion: Gaia lookup failed, {type(err).__name__}',)
    near = []
    for r in (res[0] if not _empty(res) else []):
        g_ra, g_dec = _num(r['RA_ICRS']), _num(r['DE_ICRS'])           # epoch 2016.0
        pm = [p if np.isfinite(p) else 0.0 for p in (_num(r['pmRA']), _num(r['pmDE']))]
        def at(year):
            dt = (year - 2016.0) / 3.6e6
            return g_ra + pm[0] * dt / np.cos(np.radians(g_dec)), g_dec + pm[1] * dt
        x, y = at(epoch)
        dra = (x - ra + 180) % 360 - 180
        sep = 3600 * np.hypot(dra * np.cos(np.radians(dec)), y - dec)
        if sep <= radius:
            near.append((at(2000.0), pm))
    if len(near) != 1:
        return same + ('no proper motion: ' + ('no Gaia star' if not near else f'{len(near)} Gaia stars')
                       + f' within {radius:g}"',)
    (x, y), pm = near[0]
    return x % 360, y, pm[0], pm[1], 'position and proper motion from the Gaia DR3 star there'


def simbad_object(name):
    """Position and proper motion of an object by name, as a one-row table with columns main_id,
    ra, dec (deg, epoch J2000) and pmra, pmdec (mas/yr; 0 where none is known), or None if
    nothing knows the name. In order:

      1. remembered from an earlier run (TARGETS_FILE; delete a line there to look it up afresh)
      2. SIMBAD, on any of its servers ('Gaia DR3 <number>' goes to the Gaia catalogue first)
      3. if SIMBAD is down or doesn't know it: Gaia alerts (Gaia17ceb), VSX and the Ritter & Kolb
         CV catalogue on VizieR, coordinates in the name itself, then Sesame (NED, VizieR)
    """
    global _simbad_down
    old = _remembered().get(_key(name))
    if old:
        detail(f"[targets] {name}: position remembered from {old['source'] or 'an earlier run'} ({old['date']})")
        return _row(old['name'], old['ra'], old['dec'], old['pmra'], old['pmdec'])

    if not _simbad_down:
        try:
            r = _ask_simbad(name)
            if r is not None:
                remember(name, r['ra'][0], r['dec'][0], r['pmra'][0], r['pmdec'][0], 'SIMBAD')
                return r
            print(f"[targets] SIMBAD doesn't know '{name}'; trying elsewhere")
        except SERVER_ERRORS as err:
            _simbad_down = True
            print(f"[targets] no SIMBAD server is answering ({type(err).__name__}); trying elsewhere")

    for where, look in (('the Gaia alerts site', _from_gaia_alerts), ('VSX', _from_vsx),
                        ('the Ritter & Kolb CV catalogue', _from_cv_catalogue),
                        ('the coordinates in its name', _from_name_itself), ('Sesame', _from_sesame)):
        try:
            found = look(name)
        except Exception as err:
            print(f"[targets] {where}: {type(err).__name__}: {' '.join(str(err).split())[:100]}")
            continue
        if found is None or not np.all(np.isfinite(found[:2])):
            continue
        ra, dec, pmra, pmdec, note = _with_gaia_motion(*found)
        print(f"[targets] {name}: found in {where} ({note})")
        # kept only if the motion question got an answer, so a server problem isn't remembered
        if 'lookup failed' not in note:
            remember(name, ra, dec, pmra, pmdec, where)
        return _row(name, ra, dec, pmra, pmdec)
    return None


def use_mirror(name):
    """Start every SIMBAD and VizieR query at this server: 'cds', 'harvard' or 'za'
    (the others are still tried if it fails)."""
    key = str(name).strip().lower().replace(" ", "").replace("_", "")
    if key not in _MIRROR_NAMES:
        raise ValueError(f"unknown mirror {name!r}; use 'cds', 'harvard' or 'za'")
    for service in _start:
        _start[service] = _MIRROR_NAMES[key]
    if "_Simbad" in globals():
        _set_simbad(_Simbad, SIMBAD_SERVERS[_start["SIMBAD"]])
        _set_vizier(_Vizier, VIZIER_SERVERS[_start["VizieR"]])
    print(f"[mirror_fallback] starting at {SIMBAD_SERVERS[_start['SIMBAD']]} and "
          f"{VIZIER_SERVERS[_start['VizieR']]}")


def _set_simbad(obj, server):
    obj._server = server          # astroquery >= 0.4.8 (TAP); bypasses the mirror whitelist
    obj._tap = None
    try:
        obj.SIMBAD_URL = f"https://{server}/simbad/sim-script"   # older astroquery
    except AttributeError:
        pass


def _set_vizier(obj, server):
    obj.VIZIER_SERVER = server


def _empty(result):
    """True for None or a list of tables with no rows (VizieR TableList)."""
    if result is None:
        return True
    try:
        return len(result) == 0 or all(len(t) == 0 for t in result)
    except TypeError:
        return False


def _with_fallback(func, servers, set_server, name, none_is_failure=False):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        # A query method that calls another query method internally is only looped once.
        if getattr(self, "_fallback_running", False):
            return func(self, *args, **kwargs)
        self._fallback_running = True
        first = _start[name]
        order = [first] + [k for k in range(len(servers)) if k != first]
        try:
            for n, k in enumerate(order):
                server = servers[k]
                last = n == len(order) - 1
                set_server(self, server)
                try:
                    result = func(self, *args, **kwargs)
                except SERVER_ERRORS as err:
                    if last:
                        raise
                    detail = ' '.join(str(err).split())[:120]
                    reason = type(err).__name__ + (f': {detail}' if detail else '')
                else:
                    # astroquery's VizieR returns None (no error) when the server sends
                    # back something that isn't a table, e.g. an HTML error page, and a
                    # struggling server can also answer with no rows. Both count as a
                    # failure so the next mirror is tried; the last server's answer is
                    # returned as is (and then nothing is remembered: if every server
                    # answered empty, empty is the real answer).
                    if not (none_is_failure and _empty(result)):
                        if k != _start[name]:
                            _start[name] = k
                            print(f"[mirror_fallback] {name}: using {server} for the rest of this "
                                  f"session (use_mirror('cds') to go back)")
                        return result
                    if last:
                        return result
                    reason = "no table in the response" if result is None else "empty result"
                print(f"[mirror_fallback] {name}: {server} failed "
                      f"({reason}); trying {servers[order[n + 1]]}")
        finally:
            set_server(self, servers[_start[name]])
            self._fallback_running = False
    return wrapper


def _patch(cls, servers, set_server, name, extra=(), none_is_failure=False):
    if getattr(cls, "_fallback_patched", False):
        return
    for attr in dir(cls):
        if not ((attr.startswith("query_") or attr in extra) and not attr.endswith("_async")):
            continue
        # Look the method up without binding it. astroquery wraps many query methods
        # in class_or_instance, which binds to the class on plain getattr(cls, ...);
        # wrapping that bound version loses the instance (e.g. _parse_result gets no response).
        raw = inspect.getattr_static(cls, attr)
        if isinstance(raw, class_or_instance):
            setattr(cls, attr, class_or_instance(_with_fallback(raw.fn, servers, set_server, name, none_is_failure)))
        elif inspect.isfunction(raw):
            setattr(cls, attr, _with_fallback(raw, servers, set_server, name, none_is_failure))
    cls._fallback_patched = True


for _s in SIMBAD_SERVERS:
    if hasattr(_simbad_conf, "servers_list") and _s not in _simbad_conf.servers_list:
        _simbad_conf.servers_list.append(_s)

for _scheme in ("https://", "http://"):
    _Simbad._session.mount(_scheme, _Impatient())
_patch(type(_Simbad), SIMBAD_SERVERS, _set_simbad, "SIMBAD")
_patch(type(_Vizier), VIZIER_SERVERS, _set_vizier, "VizieR",
       extra=("get_catalogs", "find_catalogs"), none_is_failure=True)
_set_simbad(_Simbad, SIMBAD_SERVERS[0])
_set_vizier(_Vizier, VIZIER_SERVERS[0])

if os.environ.get("PHOTSTARS_MIRROR", "").strip():
    use_mirror(os.environ["PHOTSTARS_MIRROR"])
