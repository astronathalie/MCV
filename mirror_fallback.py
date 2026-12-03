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

import requests
from astroquery.simbad import conf as _simbad_conf, Simbad as _Simbad
from astroquery.vizier import Vizier as _Vizier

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


def _with_fallback(func, servers, set_server, name):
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
                    return func(self, *args, **kwargs)
                except SERVER_ERRORS as err:
                    if i == len(servers) - 1:
                        raise
                    print(f"[mirror_fallback] {name}: {server} failed "
                          f"({type(err).__name__}); trying {servers[i + 1]}")
        finally:
            set_server(self, servers[0])
            self._fallback_running = False
    return wrapper


def _patch(cls, servers, set_server, name, extra=()):
    if getattr(cls, "_fallback_patched", False):
        return
    for attr in dir(cls):
        if (attr.startswith("query_") or attr in extra) and not attr.endswith("_async"):
            f = getattr(cls, attr)
            if callable(f):
                setattr(cls, attr, _with_fallback(f, servers, set_server, name))
    cls._fallback_patched = True


for _s in SIMBAD_SERVERS:
    if hasattr(_simbad_conf, "servers_list") and _s not in _simbad_conf.servers_list:
        _simbad_conf.servers_list.append(_s)

_patch(type(_Simbad), SIMBAD_SERVERS, _set_simbad, "SIMBAD")
_patch(type(_Vizier), VIZIER_SERVERS, _set_vizier, "VizieR",
       extra=("get_catalogs", "find_catalogs"))
_set_simbad(_Simbad, SIMBAD_SERVERS[0])
_set_vizier(_Vizier, VIZIER_SERVERS[0])
