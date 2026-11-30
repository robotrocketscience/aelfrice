"""Test-only shims, loaded only when this folder is on PYTHONPATH.

Clock shift (ruling 1): R11C_SHIFT_DAYS days added to datetime.now, utcnow,
today and time.time, time_ns. Same code as harness/r15_2026-11-28/shim.

Load delay (ruling 101): R16_DELAY_MODULE names one module; its first
exec in the process sleeps R16_DELAY_MS milliseconds (default 20) before
the module body runs, so the delay sits inside that import and nothing
else. Draft 14 runs it on main against a module that exists there
(harness/r16_2026-11-28/out_main.txt shim101); the build's run names
aelfrice.feature_counters.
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
