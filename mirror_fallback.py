"""
Every SIMBAD and VizieR query tries the regular CDS servers first, then the
Harvard (CfA) mirrors, then the South African (IDIA) mirrors. It moves to the
next server only when the current one can't be reached or returns a server
error.

Import this module before running any SIMBAD/VizieR query:

    import mirror_fallback  # noqa: F401

Each query starts over at CDS. If CDS is down, every query waits for the
CDS timeout before it moves on to Harvard.
"""
import functools
import inspect

import requests
from astroquery.simbad import conf as _simbad_conf, Simbad as _Simbad
from astroquery.vizier import Vizier as _Vizier
from astroquery.utils import class_or_instance

SIMBAD_SERVERS = ["simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za"]
VIZIER_SERVERS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.idia.ac.za"]

_errors = [requests.exceptions.RequestException, ConnectionError, TimeoutError]
try:
    from pyvo.dal import DALServiceError
    _errors.append(DALServiceError)
except ImportError:
    pass
SERVER_ERRORS = tuple(_errors)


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
        try:
            for i, server in enumerate(servers):
                set_server(self, server)
                try:
                    result = func(self, *args, **kwargs)
                except SERVER_ERRORS as err:
                    if i == len(servers) - 1:
                        raise
                    reason = type(err).__name__
                else:
                    # astroquery's VizieR returns None (no error) when the server sends
                    # back something that isn't a table, e.g. an HTML error page, and a
                    # struggling server can also answer with no rows. Both count as a
                    # failure so the next mirror is tried; the last server's answer is
                    # returned as is.
                    if not (none_is_failure and _empty(result)) or i == len(servers) - 1:
                        return result
                    reason = "no table in the response" if result is None else "empty result"
                print(f"[mirror_fallback] {name}: {server} failed "
                      f"({reason}); trying {servers[i + 1]}")
        finally:
            set_server(self, servers[0])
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
