"""
quietlog -- short screen output, with everything in a log file.

The programs (photstars, calczp, quickphot) print three kinds of message:
    print(...)   results, warnings and problems: on the screen and in the log
    detail(...)  what the program is doing: only in the log, or on the screen
                 too with --verbose
    once(...)    a warning that would repeat (e.g. the same frame in each pass):
                 on the screen the first time only, in the log every time
Outside these programs (e.g. photstars26.ipynb calling photplotlib directly) no
log is open, and detail and once simply print.

start(program, verbose) opens a session, log_to(path) says where the log goes
(anything printed before that is kept and written first), stop() ends it.
Logs are added to, not overwritten: each run starts with its date and command.
"""
import atexit
import datetime
import functools
import os
import shlex
import sys
import traceback

_session = None


class _Tee:
    """Stands in for sys.stdout / sys.stderr: writes to the real one and to the log."""

    def __init__(self, stream, session):
        self._stream, self._session = stream, session

    def write(self, text):
        self._session.record(text)
        return self._stream.write(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def __getattr__(self, name):       # flush, isatty, fileno, encoding...
        return getattr(self._stream, name)


class _Session:
    def __init__(self, program, verbose, command):
        self.verbose, self.seen = verbose, set()
        self.file, self.path = None, None
        self.header = f'{"=" * 70}\n{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {command or program}\n{"=" * 70}\n'
        self.start_text = []           # printed before the (first) log file was known
        self.out, self.err = sys.stdout, sys.stderr
        self.tee_out, self.tee_err = _Tee(self.out, self), _Tee(self.err, self)
        sys.stdout, sys.stderr = self.tee_out, self.tee_err

    def record(self, text):
        if self.file is None:
            self.start_text.append(text)
            return
        try:
            self.file.write(text)
            self.file.flush()
        except (OSError, ValueError):
            pass                       # a full disk must not stop the photometry

    def close_file(self):
        if self.file is not None:
            try:
                self.file.close()
            except OSError:
                pass
        self.file = None


def start(program, verbose=False, command=None):
    """Open a session. command: the line written at the top of the log."""
    global _session
    stop()
    _session = _Session(program, verbose, command)


def log_to(path):
    """Write the log to path from here on (with what was printed before the first log_to)."""
    s = _session
    if s is None:
        return
    s.close_file()
    try:
        f = open(path, 'a', encoding='utf-8')
        f.write(s.header + ''.join(s.start_text))
    except OSError as e:
        print(f'WARNING: could not write the log {path} ({e}); carrying on without it')
        return
    s.file, s.path = f, path


def stop():
    """End the session and give the screen back."""
    global _session
    s, _session = _session, None
    if s is None:
        return
    s.close_file()
    if sys.stdout is s.tee_out:
        sys.stdout = s.out
    if sys.stderr is s.tee_err:
        sys.stderr = s.err


atexit.register(stop)


def path():
    """The log being written, or None."""
    return _session.path if _session is not None else None


def _text(args, kwargs):
    return kwargs.get('sep', ' ').join(str(a) for a in args) + kwargs.get('end', '\n')


def detail(*args, **kwargs):
    """What the program is doing: the log only, unless --verbose (or no session)."""
    if _session is None or _session.verbose:
        print(*args, **kwargs)
    else:
        _session.record(_text(args, kwargs))


def once(*args, **kwargs):
    """A warning that repeats: on the screen the first time, in the log every time."""
    if _session is None or _session.verbose:
        print(*args, **kwargs)
        return
    text = _text(args, kwargs)
    if text in _session.seen:
        _session.record(text)
    else:
        _session.seen.add(text)
        print(*args, **kwargs)


def logged(program):
    """Decorator: run the function in a session; its verbose= keyword sets how much is shown."""
    def wrap(func):
        @functools.wraps(func)
        def run(*args, **kwargs):
            in_terminal = os.path.basename(sys.argv[0] or '').startswith(program)
            command = shlex.join([program] + sys.argv[1:]) if in_terminal else f'{program} (notebook)'
            start(program, bool(kwargs.get('verbose')), command)
            try:
                return func(*args, **kwargs)
            except BaseException:
                if _session is not None:
                    _session.record(traceback.format_exc())
                raise
            finally:
                stop()
        return run
    return wrap
