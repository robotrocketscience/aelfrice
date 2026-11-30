"""Test-only shims, loaded only when this folder is on PYTHONPATH.

Clock shift: R11C_SHIFT_DAYS days added to datetime.now, utcnow,
today and time.time, time_ns.

Load delay: R16_DELAY_MODULE names one module; its first
exec in the process sleeps R16_DELAY_MS milliseconds (default 20) before
the module body runs, so the delay sits inside that import and nothing
else. A run on main names a module that exists there; the build's run
names aelfrice.feature_counters.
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
