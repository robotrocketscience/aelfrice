"""Test-only shims, loaded only when this folder is on PYTHONPATH.

Clock shift: R11C_SHIFT_DAYS days added to datetime.now, utcnow,
today and time.time, time_ns.

Load delay: R16_DELAY_MODULE names one module; its first
exec in the process sleeps R16_DELAY_MS milliseconds (default 20) before
the module body runs, so the delay sits inside that import and nothing
else. A run on main names a module that exists there; the build's run
names aelfrice.feature_counters.

Named faults and the stat fault are described where they are set up.
"""

import datetime as _dt
import os
import sys
import time as _time

_days = float(os.environ.get("R11C_SHIFT_DAYS", "0") or "0")
if _days:
    _off = _dt.timedelta(days=_days)
    _real = _dt.datetime

    class _Shifted(_real):
        @classmethod
        def now(cls, tz=None):
            return _real.now(tz) + _off

        @classmethod
        def utcnow(cls):
            return _real.utcnow() + _off

        @classmethod
        def today(cls):
            return _real.today() + _off

    _dt.datetime = _Shifted
    _rt, _rtn = _time.time, _time.time_ns
    _secs = _off.total_seconds()
    _time.time = lambda: _rt() + _secs
    _time.time_ns = lambda: _rtn() + int(_secs * 1e9)

_target = os.environ.get("R16_DELAY_MODULE", "")
if _target:
    import importlib.abc as _abc
    import importlib.machinery as _mach

    _ms = float(os.environ.get("R16_DELAY_MS", "20") or "20")
    _sleep = _time.sleep

    class _DelayFinder(_abc.MetaPathFinder):
        done = False

        def find_spec(self, name, path=None, target=None):
            if name != _target or _DelayFinder.done:
                return None
            spec = _mach.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            inner = spec.loader.exec_module

            def exec_module(module, _inner=inner):
                _DelayFinder.done = True
                _sleep(_ms / 1000.0)
                _inner(module)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _DelayFinder())

# Import fault: S0_FAIL_IMPORT names one module; importing it raises
# ImportError, so a command fails at the step that first imports it.
_fail = os.environ.get("S0_FAIL_IMPORT", "")
if _fail:
    import importlib.abc as _fabc

    class _FailFinder(_fabc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == _fail:
                raise ImportError(f"S0_FAIL_IMPORT: {name}")

    sys.meta_path.insert(0, _FailFinder())

# Counter fault: S0_FC_RAISE is a comma list of names in
# aelfrice.feature_counters (`Class.method` allowed). Right after that
# module runs, each name is replaced by a function that raises
# RuntimeError, so every caller meets the fault.
_raise = [n for n in os.environ.get("S0_FC_RAISE", "").split(",") if n]
if _raise:
    import importlib.abc as _rabc
    import importlib.machinery as _rmach

    def _boom(*args, **kwargs):
        raise RuntimeError("S0_FC_RAISE")

    class _RaiseFinder(_rabc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name != "aelfrice.feature_counters":
                return None
            spec = _rmach.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            inner = spec.loader.exec_module

            def exec_module(module, _inner=inner):
                _inner(module)
                for n in _raise:
                    owner, _, attr = n.rpartition(".")
                    setattr(getattr(module, owner) if owner else module, attr, _boom)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _RaiseFinder())

# Print fault: S0_PRINT_RAISE names a text; a print whose output holds it
# raises BrokenPipeError before writing anything, as a closed reader would.
_print_raise = os.environ.get("S0_PRINT_RAISE", "")
if _print_raise:
    import builtins as _builtins

    _real_print = _builtins.print

    def _print(*args, **kwargs):
        sep = kwargs.get("sep")
        text = (" " if sep is None else sep).join(str(a) for a in args)
        if _print_raise in text:
            raise BrokenPipeError(32, "S0_PRINT_RAISE")
        _real_print(*args, **kwargs)

    _builtins.print = _print

# Named faults: S0_RAISE and S0_RAISE_ONCE are comma lists of
# `module:Name.attr` targets anywhere in the package. Right after the
# module runs, each target is replaced by a function that raises
# RuntimeError on every call (S0_RAISE), or on its first call only and
# then calls the original (S0_RAISE_ONCE). S0_TAG_FAULT=map makes the
# prompt hook's step-tag map, and S0_TAG_FAULT=block its block-level set,
# raise on every write once
# aelfrice.feature_sites.begin_tags has started collecting. S0_CALL_LOG, an
# absolute file path, gets one line per call of a replaced target and per
# write the tag fault meets. Don't name aelfrice.feature_counters here and
# in S0_FC_RAISE at once: only one of the two would patch it.
_targets: dict = {}
for _mode, _var in (("raise", "S0_RAISE"), ("once", "S0_RAISE_ONCE")):
    for _item in os.environ.get(_var, "").split(","):
        if _item:
            _mod, _, _attr = _item.partition(":")
            _targets.setdefault(_mod, []).append((_attr, _mode))
_tag_fault = os.environ.get("S0_TAG_FAULT", "")
if _tag_fault in ("map", "block"):
    _targets.setdefault("aelfrice.feature_sites", []).append(("begin_tags", "tags"))
if _targets:
    import importlib.abc as _pabc
    import importlib.machinery as _pmach

    _call_log = os.environ.get("S0_CALL_LOG", "")

    def _note(label):
        if _call_log and os.path.isabs(_call_log):
            with open(_call_log, "a", encoding="utf-8") as fh:
                fh.write(label + "\n")

    class _BadTags(dict):
        def setdefault(self, *a, **k):
            _note("tag map")
            raise RuntimeError("S0_TAG_FAULT: tag map")

    class _BadBlock(set):
        def add(self, *a, **k):
            _note("block set")
            raise RuntimeError("S0_TAG_FAULT: block set")

    def _patch(module, attr, mode):
        owner_path, _, name = attr.rpartition(".")
        owner = module
        for part in owner_path.split(".") if owner_path else ():
            owner = getattr(owner, part)
        orig = getattr(owner, name)
        label = f"{module.__name__}:{attr}"
        if mode == "tags":

            def wrapped(*a, _o=orig, **k):
                on = _o(*a, **k)
                if _tag_fault == "map" and module._tags is not None:
                    module._tags = _BadTags()
                if _tag_fault == "block" and module._block is not None:
                    module._block = _BadBlock()
                return on

        else:
            calls = [0]

            def wrapped(*a, _o=orig, _n=calls, **k):
                _note(label)
                _n[0] += 1
                if mode == "raise" or _n[0] == 1:
                    raise RuntimeError(f"S0 fault: {label}")
                return _o(*a, **k)

        setattr(owner, name, wrapped)

    class _PatchFinder(_pabc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name not in _targets:
                return None
            spec = _pmach.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            inner = spec.loader.exec_module

            def exec_module(module, _inner=inner, _name=name):
                _inner(module)
                for attr, mode in _targets[_name]:
                    _patch(module, attr, mode)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _PatchFinder())

# Stat fault: S0_OSERROR_PATHS is an os.pathsep list of paths. os.stat
# and os.lstat raise OSError (name too long) for each, as the OS does for
# a name too long for it, and S0_CALL_LOG, as above, gets one
# `<function> <path>` line per raise. Path.exists, is_dir, and is_file
# behave as on Python 3.12: they call stat and re-raise any OSError but
# ENOENT, ENOTDIR, EBADF, and ELOOP, where 3.14 returns False.
# os.path.exists, isdir, and isfile return False on any OSError.
_stat_marked = {
    p for p in os.environ.get("S0_OSERROR_PATHS", "").split(os.pathsep) if p
}
if _stat_marked:
    import errno as _errno
    import pathlib as _pathlib
    import stat as _stat

    def _stat_fault(name):
        orig = getattr(os, name)

        def wrapped(path, *a, _o=orig, **k):
            if not isinstance(path, int):
                text = os.fsdecode(os.fspath(path))
                if text in _stat_marked:
                    log = os.environ.get("S0_CALL_LOG", "")
                    if log and os.path.isabs(log):
                        with open(
                            log, "a", encoding="utf-8", errors="backslashreplace"
                        ) as fh:
                            fh.write(f"{name} {text}\n")
                    code = _errno.ENAMETOOLONG
                    raise OSError(code, os.strerror(code), text)
            return _o(path, *a, **k)

        setattr(os, name, wrapped)

    _stat_fault("stat")
    _stat_fault("lstat")

    _ignored = (_errno.ENOENT, _errno.ENOTDIR, _errno.EBADF, _errno.ELOOP)

    def _as_312(test):
        def check(self, *, follow_symlinks=True):
            try:
                st = self.stat(follow_symlinks=follow_symlinks)
            except OSError as e:
                if getattr(e, "errno", None) not in _ignored:
                    raise
                return False
            except ValueError:
                return False
            return test(st.st_mode)

        return check

    _pathlib.Path.exists = _as_312(lambda _mode: True)
    _pathlib.Path.is_dir = _as_312(_stat.S_ISDIR)
    _pathlib.Path.is_file = _as_312(_stat.S_ISREG)

# Working folder fault: S0_GETCWD_FAULT=1 makes os.getcwd and os.getcwdb
# raise PermissionError, as they do when an ancestor of the working folder
# can't be searched. S0_CALL_LOG, as above, gets one line per raise.
if os.environ.get("S0_GETCWD_FAULT") == "1":
    import errno as _cwd_errno

    def _cwd_fault(name):
        def wrapped():
            log = os.environ.get("S0_CALL_LOG", "")
            if log and os.path.isabs(log):
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write(f"{name}\n")
            code = _cwd_errno.EACCES
            raise PermissionError(code, os.strerror(code))

        setattr(os, name, wrapped)

    _cwd_fault("getcwd")
    _cwd_fault("getcwdb")
