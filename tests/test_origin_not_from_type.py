"""#2013 & #2022: belief origins are not set from belief types.

Two writers used to give every `correction` whose origin is `unknown` the
origin `user_corrected`: the one-shot origin backfill in `store.py`, and the
row conversion in `migrate.py`. Nothing shows that the user made those
corrections. Both writers keep the lock rule: a locked belief whose origin
is `unknown` becomes `user_stated`.

The opt-in Stop-hook auto-lock (`AELF_AUTOLOCK_CORRECTIONS=1` and
`_autolock_candidates` in `hook.py`) was removed by #2041. #2022 extends the
AST source scan below to catch cross-function type-to-origin flows—where a
helper checking belief `type` feeds candidates, values, or control flow into an
origin write or origin-writing helper—so that pattern cannot return.

The tests drive a real store file. The backfill runs only on a writable
open of a store that has no `origin_backfill_complete` marker, so each
store test deletes that row first.
"""
from __future__ import annotations

import ast
import io
import re
import sqlite3
from pathlib import Path

import pytest

from aelfrice import models
from aelfrice.cli import main
from aelfrice.models import (
    BELIEF_CORRECTION,
    BELIEF_FACTUAL,
    BELIEF_TYPES,
    LOCK_NONE,
    LOCK_USER,
    ORIGIN_UNKNOWN,
    ORIGIN_USER_CORRECTED,
    ORIGIN_USER_STATED,
    Belief,
)
from aelfrice.store import SCHEMA_META_ORIGIN_BACKFILL, MemoryStore

_SRC = Path(__file__).resolve().parents[1] / "src" / "aelfrice"

UNLOCKED_CORRECTION = "c0rrect10n00001"
LOCKED_FACTUAL = "l0cked0fact0001"
LOCKED_CORRECTION = "l0cked0c0rr0001"
ALREADY_CORRECTED = "a1readyc0rr0001"


def _belief(bid: str, btype: str, *, locked: bool, origin: str) -> Belief:
    return Belief(
        id=bid,
        content=f"belief {bid} for the #2013 origin test",
        content_hash=f"h-{bid}",
        alpha=9.0 if locked else 1.0,
        beta=0.5,
        type=btype,
        lock_level=LOCK_USER if locked else LOCK_NONE,
        locked_at="2026-01-01T00:00:00+00:00" if locked else None,
        created_at="2026-01-01T00:00:00+00:00",
        last_retrieved_at=None,
        origin=origin,
    )


def _seed(db: Path) -> None:
    """Write a store whose rows look like a store from before the backfill.

    The rows are inserted with an explicit origin, then set back to
    `unknown` with raw SQL, and the backfill marker is deleted. The next
    writable open then runs the backfill on these rows.
    """
    store = MemoryStore(str(db))
    try:
        store.insert_belief(_belief(
            UNLOCKED_CORRECTION, BELIEF_CORRECTION,
            locked=False, origin=ORIGIN_UNKNOWN,
        ))
        store.insert_belief(_belief(
            LOCKED_FACTUAL, BELIEF_FACTUAL,
            locked=True, origin=ORIGIN_USER_STATED,
        ))
        store.insert_belief(_belief(
            LOCKED_CORRECTION, BELIEF_CORRECTION,
            locked=True, origin=ORIGIN_USER_STATED,
        ))
        store.insert_belief(_belief(
            ALREADY_CORRECTED, BELIEF_CORRECTION,
            locked=False, origin=ORIGIN_USER_CORRECTED,
        ))
    finally:
        store.close()
    raw = sqlite3.connect(str(db))
    try:
        raw.execute(
            "UPDATE beliefs SET origin = ? WHERE id IN (?, ?, ?)",
            (ORIGIN_UNKNOWN, UNLOCKED_CORRECTION, LOCKED_FACTUAL,
             LOCKED_CORRECTION),
        )
        raw.execute(
            "DELETE FROM schema_meta WHERE key = ?",
            (SCHEMA_META_ORIGIN_BACKFILL,),
        )
        raw.commit()
    finally:
        raw.close()


def _raw_origins(db: Path) -> dict[str, str]:
    raw = sqlite3.connect(str(db))
    try:
        return dict(raw.execute("SELECT id, origin FROM beliefs").fetchall())
    finally:
        raw.close()


def _raw_marker(db: Path) -> str | None:
    raw = sqlite3.connect(str(db))
    try:
        row = raw.execute(
            "SELECT value FROM schema_meta WHERE key = ?",
            (SCHEMA_META_ORIGIN_BACKFILL,),
        ).fetchone()
    finally:
        raw.close()
    return None if row is None else str(row[0])


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    db = tmp_path / "pre_backfill.db"
    _seed(db)
    origins = _raw_origins(db)
    # Confirms the seed, so a later pass proves the open did the work.
    assert origins[UNLOCKED_CORRECTION] == ORIGIN_UNKNOWN
    assert origins[LOCKED_FACTUAL] == ORIGIN_UNKNOWN
    assert origins[LOCKED_CORRECTION] == ORIGIN_UNKNOWN
    assert origins[ALREADY_CORRECTED] == ORIGIN_USER_CORRECTED
    assert _raw_marker(db) is None
    return db


def _open_writable(db: Path) -> None:
    MemoryStore(str(db)).close()


# --- store backfill -------------------------------------------------------


def test_backfill_leaves_unlocked_correction_unknown(seeded_db: Path) -> None:
    _open_writable(seeded_db)
    assert _raw_origins(seeded_db)[UNLOCKED_CORRECTION] == ORIGIN_UNKNOWN


def test_backfill_writes_its_marker(seeded_db: Path) -> None:
    _open_writable(seeded_db)
    assert _raw_marker(seeded_db) is not None


def test_backfill_marks_locked_unknown_user_stated(seeded_db: Path) -> None:
    _open_writable(seeded_db)
    origins = _raw_origins(seeded_db)
    assert origins[LOCKED_FACTUAL] == ORIGIN_USER_STATED
    assert origins[LOCKED_CORRECTION] == ORIGIN_USER_STATED


def test_backfill_keeps_existing_user_corrected(seeded_db: Path) -> None:
    _open_writable(seeded_db)
    assert _raw_origins(seeded_db)[ALREADY_CORRECTED] == ORIGIN_USER_CORRECTED


def test_read_only_open_runs_no_backfill(seeded_db: Path) -> None:
    store = MemoryStore(str(seeded_db), read_only=True)
    try:
        assert store.read_only
    finally:
        store.close()
    origins = _raw_origins(seeded_db)
    # The locked row is the one the backfill would change after the fix,
    # so it is the row that shows whether the backfill ran.
    assert origins[LOCKED_FACTUAL] == ORIGIN_UNKNOWN
    assert origins[UNLOCKED_CORRECTION] == ORIGIN_UNKNOWN
    assert _raw_marker(seeded_db) is None


# --- aelf migrate -----------------------------------------------------------


@pytest.fixture
def migrated_origins(
    seeded_db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> dict[str, str]:
    """Run `aelf migrate --apply --all` from `seeded_db` into a new store.

    The source is read through a read-only connection, so its rows keep
    origin `unknown`. The target store is new: its first open stamps the
    marker before any row lands, so the target's own backfill cannot set
    an origin on the copied rows. Only the migrate conversion can.
    """
    target = tmp_path / "target" / "memory.db"
    target.parent.mkdir()
    monkeypatch.setenv("AELFRICE_DB", str(target))
    out = io.StringIO()
    code = main(
        ["migrate", "--from", str(seeded_db), "--apply", "--all", "--yes"],
        out=out,
    )
    assert code == 0, out.getvalue()
    assert _raw_origins(seeded_db)[UNLOCKED_CORRECTION] == ORIGIN_UNKNOWN
    origins = _raw_origins(target)
    assert set(origins) == {
        UNLOCKED_CORRECTION, LOCKED_FACTUAL, LOCKED_CORRECTION,
        ALREADY_CORRECTED,
    }, out.getvalue()
    return origins


def test_migrate_leaves_unlocked_correction_unknown(
    migrated_origins: dict[str, str],
) -> None:
    assert migrated_origins[UNLOCKED_CORRECTION] == ORIGIN_UNKNOWN


def test_migrate_marks_locked_unknown_user_stated(
    migrated_origins: dict[str, str],
) -> None:
    assert migrated_origins[LOCKED_FACTUAL] == ORIGIN_USER_STATED
    assert migrated_origins[LOCKED_CORRECTION] == ORIGIN_USER_STATED


def test_migrate_keeps_existing_user_corrected(
    migrated_origins: dict[str, str],
) -> None:
    assert migrated_origins[ALREADY_CORRECTED] == ORIGIN_USER_CORRECTED


# --- source scan ------------------------------------------------------------

# A SQL origin write keyed on the type column. The pattern matches an
# `UPDATE beliefs ... SET ... origin = ...` statement that, before the
# statement ends at `;`, compares a column named exactly `type` with `=`,
# `==`, or `IN`. `\btype\b` does not match `content_type` or `edge_type`,
# because `_` is a word character. The lock rule (`WHERE origin = 'unknown'
# AND lock_level = 'user'`) has no `type` column, so it does not match.
_SQL_ORIGIN_FROM_TYPE = re.compile(
    r"\bUPDATE\s+beliefs\s+SET\b[^;]*?\borigin\s*=[^;]*?"
    r"\btype\b\s*(?:==|=|\bIN\b)",
    re.IGNORECASE | re.DOTALL,
)

# The names in models.py that hold a belief type, such as BELIEF_CORRECTION.
# Scope names such as BELIEF_SCOPE_PROJECT share the prefix but hold no
# type, so the set lists only names whose value is in BELIEF_TYPES.
_BELIEF_TYPE_NAMES: frozenset[str] = frozenset(
    name for name, value in vars(models).items()
    if name.startswith("BELIEF_") and isinstance(value, str)
    and value in BELIEF_TYPES
)


def _reads_belief_type(node: ast.AST) -> bool:
    """True when `node` reads a belief's type.

    A read is one of `x.type`, `x["type"]`, a name `belief_type`, or a
    name from `_BELIEF_TYPE_NAMES`. A call to the builtin `type()` is a
    name `type`, not any of these, so `type(x) is dict` does not count.
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == "type":
            return True
        if (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == "type"
        ):
            return True
        if isinstance(sub, ast.Name) and (
            sub.id == "belief_type" or sub.id in _BELIEF_TYPE_NAMES
        ):
            return True
    return False


def _checks_belief_type_value(node: ast.AST) -> bool:
    """True when `node` inspects, compares, or indexes on a belief's type.

    Differs from `_reads_belief_type` by ignoring bare `isinstance(belief_type, str)`
    or truthiness checks on a `belief_type` variable while still catching
    `x.type`, `x["type"]`, `_BELIEF_TYPE_NAMES`, comparisons (`belief_type == ...`),
    and mapping subscripts (`TYPE_MAP[belief_type]`).
    """
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr == "type":
            return True
        if (
            isinstance(sub, ast.Subscript)
            and isinstance(sub.slice, ast.Constant)
            and sub.slice.value == "type"
        ):
            return True
        if isinstance(sub, ast.Name) and sub.id in _BELIEF_TYPE_NAMES:
            return True
        if isinstance(sub, ast.Compare) and _reads_belief_type(sub):
            return True
        if isinstance(sub, ast.Subscript) and _reads_belief_type(sub.slice):
            return True
    return False


def _is_origin_target(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id == "origin"
    if isinstance(node, ast.Attribute):
        return node.attr == "origin"
    if isinstance(node, ast.Subscript):
        return (
            isinstance(node.slice, ast.Constant)
            and node.slice.value == "origin"
        )
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_is_origin_target(elt) for elt in node.elts)
    return False


def _origin_write_targets_and_value(
    node: ast.AST,
) -> tuple[list[ast.expr], ast.expr | None] | tuple[None, None]:
    """Return `(origin_targets, value)` when `node` writes an origin, else `(None, None)`.

    A write is an assignment whose target is an origin, or an `origin=`
    keyword in a call. An annotated assignment with no value writes none.
    """
    targets: list[ast.expr] = []
    value: ast.expr | None = None
    if isinstance(node, ast.Assign):
        targets, value = node.targets, node.value
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets, value = [node.target], node.value
    elif isinstance(node, ast.keyword) and node.arg == "origin":
        return [], node.value
    matched = [t for t in targets if _is_origin_target(t)]
    if matched:
        return matched, value
    return None, None


def _origin_write_value(node: ast.AST) -> ast.expr | None:
    """The value `node` writes to an origin, or None when it writes none."""
    targets, value = _origin_write_targets_and_value(node)
    return value if targets is not None else None


def _is_origin_passthrough_kw(node: ast.AST) -> bool:
    """True for `origin=x.origin` or `origin=x['origin']` keyword forwarding.

    Row hydration helpers such as `_row_to_belief` copy an existing stored
    `origin` field verbatim; they do not set or mutate an origin.
    """
    if not (isinstance(node, ast.keyword) and node.arg == "origin"):
        return False
    val = node.value
    if isinstance(val, ast.Attribute) and val.attr == "origin":
        return True
    return (
        isinstance(val, ast.Subscript)
        and isinstance(val.slice, ast.Constant)
        and val.slice.value == "origin"
    )


def _line(node: ast.AST) -> int:
    """The line `node` starts on. Every node the scan reports has one."""
    return int(getattr(node, "lineno", 0))


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _target_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in node.elts:
            out.extend(_target_names(elt))
        return out
    return []


def _iter_fn_body_nodes(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.AST]:
    """Collect AST nodes inside `fn.body`, excluding nested def/class bodies."""
    nodes: list[ast.AST] = []
    stack: list[ast.AST] = list(fn.body)
    while stack:
        current = stack.pop()
        nodes.append(current)
        for child in ast.iter_child_nodes(current):
            if not isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                stack.append(child)
    return nodes


def _expr_uses_type_check(
    expr: ast.AST,
    type_checkers: set[str],
    tainted_vars: set[str],
) -> bool:
    """True when `expr` evaluates or carries the output of a belief-type check."""
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Call) and _call_name(sub) in type_checkers:
            return True
        if isinstance(sub, ast.Name) and (
            sub.id in tainted_vars or sub.id in type_checkers
        ):
            return True
        if isinstance(sub, ast.comprehension) and any(
            _checks_belief_type_value(cond)
            or _expr_uses_type_check(cond, type_checkers, tainted_vars)
            for cond in sub.ifs
        ):
            return True
        if isinstance(sub, ast.IfExp) and (
            _checks_belief_type_value(sub.test)
            or _expr_uses_type_check(sub.test, type_checkers, tainted_vars)
        ):
            return True
        if isinstance(sub, ast.Compare) and _reads_belief_type(sub):
            return True
        if isinstance(sub, ast.Subscript) and _reads_belief_type(sub.slice):
            return True
    return False


_TYPE_RETURN_EXPR_NODES = (
    ast.Attribute,
    ast.Subscript,
    ast.BoolOp,
    ast.Compare,
    ast.UnaryOp,
    ast.IfExp,
    ast.ListComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.DictComp,
)


def _fn_is_type_checker(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    type_checkers: set[str],
) -> bool:
    for sub in _iter_fn_body_nodes(fn):
        if isinstance(sub, (ast.If, ast.IfExp, ast.While)) and (
            _checks_belief_type_value(sub.test)
            or _expr_uses_type_check(sub.test, type_checkers, set())
        ):
            return True
        if isinstance(sub, ast.comprehension) and any(
            _checks_belief_type_value(cond)
            or _expr_uses_type_check(cond, type_checkers, set())
            for cond in sub.ifs
        ):
            return True
        if isinstance(sub, ast.Match) and _reads_belief_type(sub.subject):
            return True
        if isinstance(sub, ast.Compare) and _reads_belief_type(sub):
            return True
        if isinstance(sub, ast.Return) and sub.value is not None and (
            (
                isinstance(sub.value, _TYPE_RETURN_EXPR_NODES)
                and _checks_belief_type_value(sub.value)
            )
            or _expr_uses_type_check(sub.value, type_checkers, set())
        ):
            return True
    return False


def _collect_type_checkers(
    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef],
) -> set[str]:
    """Names of functions that branch, filter, compare, or select on belief type."""
    type_checkers: set[str] = set()
    changed = True
    while changed:
        changed = False
        for fn in funcs:
            if fn.name not in type_checkers and _fn_is_type_checker(
                fn, type_checkers
            ):
                type_checkers.add(fn.name)
                changed = True
    return type_checkers


def _collect_origin_writers(
    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef],
) -> set[str]:
    """Names of functions that write an origin or call another origin writer."""
    origin_writers: set[str] = set()
    changed = True
    while changed:
        changed = False
        for fn in funcs:
            if fn.name in origin_writers:
                continue
            for sub in _iter_fn_body_nodes(fn):
                targets, _ = _origin_write_targets_and_value(sub)
                if targets is not None and not _is_origin_passthrough_kw(sub):
                    origin_writers.add(fn.name)
                    changed = True
                    break
                if (
                    isinstance(sub, ast.Call)
                    and _call_name(sub) in origin_writers
                ):
                    origin_writers.add(fn.name)
                    changed = True
                    break
    return origin_writers


def _is_pure_type_cond(
    test: ast.expr,
    type_checkers: set[str],
    tainted_vars: set[str],
) -> bool:
    if isinstance(test, ast.BoolOp):
        return all(
            _is_pure_type_cond(v, type_checkers, tainted_vars)
            for v in test.values
        )
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _is_pure_type_cond(test.operand, type_checkers, tainted_vars)
    return _checks_belief_type_value(test) or _expr_uses_type_check(
        test, type_checkers, tainted_vars
    )


def _scan_expr_for_origin_sites(
    expr: ast.AST,
    *,
    type_checkers: set[str],
    origin_writers: set[str],
    tainted_vars: set[str],
    guard_active: bool,
    lines: list[int],
) -> None:
    if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return

    targets, val = _origin_write_targets_and_value(expr)
    if targets is not None:
        tainted_target = any(
            _expr_uses_type_check(t, type_checkers, tainted_vars)
            for t in targets
        )
        tainted_val = val is not None and (
            _reads_belief_type(val)
            or _expr_uses_type_check(val, type_checkers, tainted_vars)
        )
        if guard_active or tainted_target or tainted_val:
            lines.append(_line(expr))

    if isinstance(expr, ast.Call) and _call_name(expr) in origin_writers:
        tainted_arg = any(
            _expr_uses_type_check(arg, type_checkers, tainted_vars)
            for arg in expr.args
        ) or any(
            _expr_uses_type_check(kw.value, type_checkers, tainted_vars)
            for kw in expr.keywords
        )
        if guard_active or tainted_arg:
            lines.append(_line(expr))

    if isinstance(expr, ast.IfExp):
        cond_hit = _checks_belief_type_value(expr.test) or _expr_uses_type_check(
            expr.test, type_checkers, tainted_vars
        )
        sub_guard = guard_active or cond_hit
        _scan_expr_for_origin_sites(
            expr.test,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=tainted_vars,
            guard_active=guard_active,
            lines=lines,
        )
        _scan_expr_for_origin_sites(
            expr.body,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=tainted_vars,
            guard_active=sub_guard,
            lines=lines,
        )
        _scan_expr_for_origin_sites(
            expr.orelse,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=tainted_vars,
            guard_active=sub_guard,
            lines=lines,
        )
        return

    if isinstance(
        expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
    ):
        comp_guard = guard_active
        comp_tainted = set(tainted_vars)
        for gen in expr.generators:
            _scan_expr_for_origin_sites(
                gen.iter,
                type_checkers=type_checkers,
                origin_writers=origin_writers,
                tainted_vars=comp_tainted,
                guard_active=comp_guard,
                lines=lines,
            )
            if _expr_uses_type_check(gen.iter, type_checkers, comp_tainted):
                comp_tainted.update(_target_names(gen.target))
            for cond in gen.ifs:
                _scan_expr_for_origin_sites(
                    cond,
                    type_checkers=type_checkers,
                    origin_writers=origin_writers,
                    tainted_vars=comp_tainted,
                    guard_active=comp_guard,
                    lines=lines,
                )
                if _checks_belief_type_value(cond) or _expr_uses_type_check(
                    cond, type_checkers, comp_tainted
                ):
                    comp_guard = True
        elts = (
            [expr.key, expr.value]
            if isinstance(expr, ast.DictComp)
            else [expr.elt]
        )
        for elt in elts:
            _scan_expr_for_origin_sites(
                elt,
                type_checkers=type_checkers,
                origin_writers=origin_writers,
                tainted_vars=comp_tainted,
                guard_active=comp_guard,
                lines=lines,
            )
        return

    for child in ast.iter_child_nodes(expr):
        _scan_expr_for_origin_sites(
            child,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=tainted_vars,
            guard_active=guard_active,
            lines=lines,
        )


def _scan_stmts_for_origin_sites(
    stmts: list[ast.stmt],
    *,
    type_checkers: set[str],
    origin_writers: set[str],
    tainted_vars: set[str],
    guard_active: bool,
    lines: list[int],
) -> set[str]:
    """Walk `stmts`, tracking tainted locals and type-guarded control flow."""
    local_tainted = set(tainted_vars)
    active_guard = guard_active

    def recurse(
        sub_stmts: list[ast.stmt],
        *,
        tainted: set[str] | None = None,
        guard: bool | None = None,
    ) -> set[str]:
        return _scan_stmts_for_origin_sites(
            sub_stmts,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=local_tainted if tainted is None else tainted,
            guard_active=active_guard if guard is None else guard,
            lines=lines,
        )

    for stmt in stmts:
        if isinstance(
            stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            continue
        if isinstance(stmt, ast.If):
            _scan_expr_for_origin_sites(
                stmt.test,
                type_checkers=type_checkers,
                origin_writers=origin_writers,
                tainted_vars=local_tainted,
                guard_active=active_guard,
                lines=lines,
            )
            is_type_cond = _checks_belief_type_value(
                stmt.test
            ) or _expr_uses_type_check(
                stmt.test, type_checkers, local_tainted
            )
            body_tainted = recurse(stmt.body, guard=active_guard or is_type_cond)
            is_plain_else = bool(stmt.orelse) and not (
                len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
            )
            else_guard = active_guard or (
                is_plain_else
                and _is_pure_type_cond(stmt.test, type_checkers, local_tainted)
            )
            else_tainted = recurse(stmt.orelse, guard=else_guard)
            local_tainted |= body_tainted | else_tainted
            if (
                is_type_cond
                and stmt.body
                and isinstance(
                    stmt.body[-1],
                    (ast.Return, ast.Continue, ast.Break, ast.Raise),
                )
            ):
                active_guard = True
            continue
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            _scan_expr_for_origin_sites(
                stmt.iter,
                type_checkers=type_checkers,
                origin_writers=origin_writers,
                tainted_vars=local_tainted,
                guard_active=active_guard,
                lines=lines,
            )
            loop_tainted = set(local_tainted)
            loop_targets = set(_target_names(stmt.target))
            if _expr_uses_type_check(stmt.iter, type_checkers, local_tainted):
                loop_tainted.update(loop_targets)
            after_body = recurse(stmt.body, tainted=loop_tainted)
            after_else = recurse(stmt.orelse)
            local_tainted |= (after_body - loop_targets) | after_else
            continue
        if isinstance(stmt, ast.While):
            _scan_expr_for_origin_sites(
                stmt.test,
                type_checkers=type_checkers,
                origin_writers=origin_writers,
                tainted_vars=local_tainted,
                guard_active=active_guard,
                lines=lines,
            )
            is_type_cond = _checks_belief_type_value(
                stmt.test
            ) or _expr_uses_type_check(
                stmt.test, type_checkers, local_tainted
            )
            local_tainted |= recurse(
                stmt.body, guard=active_guard or is_type_cond
            )
            local_tainted |= recurse(stmt.orelse)
            continue
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                _scan_expr_for_origin_sites(
                    item.context_expr,
                    type_checkers=type_checkers,
                    origin_writers=origin_writers,
                    tainted_vars=local_tainted,
                    guard_active=active_guard,
                    lines=lines,
                )
            local_tainted |= recurse(stmt.body)
            continue
        if isinstance(stmt, ast.Try):
            local_tainted |= recurse(stmt.body)
            for handler in stmt.handlers:
                local_tainted |= recurse(handler.body)
            local_tainted |= recurse(stmt.orelse)
            local_tainted |= recurse(stmt.finalbody)
            continue

        _scan_expr_for_origin_sites(
            stmt,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=local_tainted,
            guard_active=active_guard,
            lines=lines,
        )
        if isinstance(stmt, ast.Assign):
            is_tainted = active_guard or _expr_uses_type_check(
                stmt.value, type_checkers, local_tainted
            )
            for target in stmt.targets:
                names = _target_names(target)
                if is_tainted:
                    local_tainted.update(names)
                else:
                    local_tainted.difference_update(names)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            names = _target_names(stmt.target)
            if active_guard or _expr_uses_type_check(
                stmt.value, type_checkers, local_tainted
            ):
                local_tainted.update(names)
            else:
                local_tainted.difference_update(names)
        elif isinstance(stmt, ast.AugAssign):
            if active_guard or _expr_uses_type_check(
                stmt.value, type_checkers, local_tainted
            ):
                local_tainted.update(_target_names(stmt.target))
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if (
                active_guard
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.attr
                in ("append", "extend", "add", "update", "insert")
            ):
                local_tainted.add(stmt.value.func.value.id)
    return local_tainted


def _origin_from_type_sites(tree: ast.AST) -> list[int]:
    """Line numbers where Python code sets an origin from a belief type.

    Flags both single-function sites and cross-function/helper flows:

    - An `if` (or early-exit guard / ternary / comprehension filter) whose test
      checks a belief type and whose controlled statements write an origin or
      call an origin-writing helper.
    - An origin write whose value or target carries a belief-type check or
      the output of a belief-type-checking helper.
    - A call to an origin-writing helper whose argument carries filtered or
      computed results from a belief-type check or type-checking helper.
    """
    funcs = [
        node for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    type_checkers = _collect_type_checkers(funcs)
    origin_writers = _collect_origin_writers(funcs)

    lines: list[int] = []
    if isinstance(tree, ast.Module):
        _scan_stmts_for_origin_sites(
            tree.body,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=set(),
            guard_active=False,
            lines=lines,
        )
    for fn in funcs:
        _scan_stmts_for_origin_sites(
            fn.body,
            type_checkers=type_checkers,
            origin_writers=origin_writers,
            tainted_vars=set(),
            guard_active=False,
            lines=lines,
        )
    return sorted(set(lines))


def _sql_sites(tree: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        elif isinstance(node, ast.JoinedStr):
            text = "".join(
                v.value for v in node.values
                if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
        else:
            continue
        if _SQL_ORIGIN_FROM_TYPE.search(text):
            lines.append(node.lineno)
    return lines


@pytest.mark.source_scan
def test_no_source_file_sets_origin_in_a_belief_type_check() -> None:
    """Find any belief type check that drives an origin write.

    The scan flags an `if` (or guard/filter) whose test checks a belief type
    and leads to an origin write, an origin write whose value or target reads
    a belief-type check, a SQL `UPDATE` that sets origin with a type
    predicate, and cross-function/helper flows where a belief-type-checking
    helper feeds candidates, values, or control flow into an origin write or
    origin-writing helper (the two-function shape #2022 was opened for,
    after #2041 removed `AELF_AUTOLOCK_CORRECTIONS=1` from `hook.py`).
    """
    files = sorted(_SRC.rglob("*.py"))
    assert files, f"no source files found under {_SRC}"
    hits: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(_SRC)
        hits.extend(f"{rel}:{n} (SQL)" for n in _sql_sites(tree))
        hits.extend(f"{rel}:{n}" for n in _origin_from_type_sites(tree))
    assert not hits, (
        "these sites set a belief's origin from its type (#2013): "
        + ", ".join(hits)
    )


def test_scan_patterns_catch_both_removed_writers() -> None:
    """The scan flags the two writers #2013 removes, written out here.

    Without this, a scan that matched nothing would also pass.
    """
    store_rule = (
        "UPDATE beliefs SET origin = 'user_corrected' "
        "WHERE origin = 'unknown' AND type = 'correction'"
    )
    lock_rule = (
        "UPDATE beliefs SET origin = 'user_stated' "
        "WHERE origin = 'unknown' AND lock_level = 'user'"
    )
    assert _SQL_ORIGIN_FROM_TYPE.search(store_rule)
    assert not _SQL_ORIGIN_FROM_TYPE.search(lock_rule)

    migrate_rule = ast.parse(
        "if origin == ORIGIN_UNKNOWN:\n"
        "    if lock_level == LOCK_USER:\n"
        "        origin = ORIGIN_USER_STATED\n"
        "    elif row['type'] == BELIEF_CORRECTION:\n"
        "        origin = ORIGIN_USER_CORRECTED\n"
    )
    assert _origin_from_type_sites(migrate_rule) == [5]
    lock_only = ast.parse(
        "if origin == ORIGIN_UNKNOWN:\n"
        "    if lock_level == LOCK_USER:\n"
        "        origin = ORIGIN_USER_STATED\n"
    )
    assert _origin_from_type_sites(lock_only) == []
    unrelated = ast.parse(
        "if type(x) is dict and scope == BELIEF_SCOPE_PROJECT:\n"
        "    origin = ORIGIN_USER_STATED\n"
        "if belief.type == BELIEF_CORRECTION:\n"
        "    precedence = PRECEDENCE_USER_CORRECTED\n"
    )
    assert _origin_from_type_sites(unrelated) == []


def test_scan_catches_cross_function_type_to_origin_flows() -> None:
    """#2022: the scan flags two-function type->origin flows without false positives."""
    old_2022_shape = ast.parse(
        "def _belief_is_correction_class(b):\n"
        "    return b.type == BELIEF_CORRECTION or b.origin in _AGENT_ORIGINS\n"
        "\n"
        "def _autolock_candidates(store, candidates, stderr):\n"
        "    for b in candidates:\n"
        "        b.lock_level = LOCK_USER\n"
        "        b.origin = ORIGIN_USER_STATED\n"
        "        store.update_belief(b)\n"
        "\n"
        "def stop_hook(store, session_id, serr):\n"
        "    candidates = _collect_lock_candidates(store, session_id)\n"
        "    _autolock_candidates(\n"
        "        store,\n"
        "        [c for c in candidates if _belief_is_correction_class(c)],\n"
        "        serr,\n"
        "    )\n"
    )
    assert _origin_from_type_sites(old_2022_shape) == [12]

    via_local_append = ast.parse(
        "def _belief_is_correction_class(b):\n"
        "    return b.type == BELIEF_CORRECTION\n"
        "\n"
        "def _autolock_candidates(store, candidates, stderr):\n"
        "    for b in candidates:\n"
        "        b.origin = ORIGIN_USER_STATED\n"
        "\n"
        "def stop_hook(store, candidates, serr):\n"
        "    to_lock = []\n"
        "    for c in candidates:\n"
        "        if _belief_is_correction_class(c):\n"
        "            to_lock.append(c)\n"
        "    _autolock_candidates(store, to_lock, serr)\n"
    )
    assert _origin_from_type_sites(via_local_append) == [13]

    guard_in_writer = ast.parse(
        "def _belief_is_correction_class(b):\n"
        "    return b.type == BELIEF_CORRECTION\n"
        "\n"
        "def _autolock_candidates(store, candidates, stderr):\n"
        "    for b in candidates:\n"
        "        if not _belief_is_correction_class(b):\n"
        "            continue\n"
        "        b.origin = ORIGIN_USER_STATED\n"
    )
    assert _origin_from_type_sites(guard_in_writer) == [8]

    origin_value_helper = ast.parse(
        "def _origin_for_type(b):\n"
        "    if b.type == BELIEF_CORRECTION:\n"
        "        return ORIGIN_USER_STATED\n"
        "    return ORIGIN_UNKNOWN\n"
        "\n"
        "def _write_origin(b, origin_value):\n"
        "    b.origin = origin_value\n"
        "\n"
        "def apply(b):\n"
        "    chosen = _origin_for_type(b)\n"
        "    _write_origin(b, chosen)\n"
    )
    assert _origin_from_type_sites(origin_value_helper) == [11]

    unrelated_helpers = ast.parse(
        "def _belief_is_correction_class(b):\n"
        "    return b.type == BELIEF_CORRECTION\n"
        "\n"
        "def _format_stop_prompt(candidates):\n"
        "    return '\\n'.join(f'{b.id} ({b.type}, origin={b.origin})' for b in candidates)\n"
        "\n"
        "def _row_to_belief(row):\n"
        "    return Belief(id=row['id'], type=row['type'], origin=row['origin'])\n"
        "\n"
        "def _maybe_core_gate_session_end(store, session_id):\n"
        "    store.create_core_gate_batch([], origin='session_end')\n"
        "\n"
        "def stop_hook(store, session_id, serr):\n"
        "    candidates = [c for c in _collect(store) if _belief_is_correction_class(c)]\n"
        "    serr.write(_format_stop_prompt(candidates))\n"
        "    _maybe_core_gate_session_end(store, session_id)\n"
    )
    assert _origin_from_type_sites(unrelated_helpers) == []
