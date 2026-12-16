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
"""
import functools
import inspect
import os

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

# Which server each service starts at (index into its list); moved when one fails
# and another works, or by use_mirror / PHOTSTARS_MIRROR.
_start = {"SIMBAD": 0, "VizieR": 0}
_MIRROR_NAMES = {"cds": 0, "harvard": 1, "cfa": 1, "h": 1, "za": 2, "idia": 2, "southafrica": 2}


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
                    reason = type(err).__name__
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

_patch(type(_Simbad), SIMBAD_SERVERS, _set_simbad, "SIMBAD")
_patch(type(_Vizier), VIZIER_SERVERS, _set_vizier, "VizieR",
       extra=("get_catalogs", "find_catalogs"), none_is_failure=True)
_set_simbad(_Simbad, SIMBAD_SERVERS[0])
_set_vizier(_Vizier, VIZIER_SERVERS[0])

if os.environ.get("PHOTSTARS_MIRROR", "").strip():
    use_mirror(os.environ["PHOTSTARS_MIRROR"])
