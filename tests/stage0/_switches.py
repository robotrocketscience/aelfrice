"""Row switches for S0-03, from DESIGN.md sections 10.1 to 10.7b.

Each entry is (row, env name, env value that flips the default, TOML
section, TOML key, TOML value that flips the default). A name DESIGN.md
cites only as `file:line` is taken from the repo's own docs
(docs/user/CONFIG.md and docs/*.md); the tests don't read src/. Rows whose
env name or TOML key neither source gives are listed in UNNAMED and their
flip case fails with that reason (ACCEPTANCE.md S0-03; R2-09).
"""

from __future__ import annotations

# row: (env, env_flip_value, toml_section, toml_key, toml_flip_value)
SWITCHES: dict[
    str, tuple[str | None, str | None, str | None, str | None, str | None]
] = {
    "L01": ("AELFRICE_ENTITY_INDEX", "0", "retrieval", "entity_index_enabled", "false"),
    "L02": ("AELFRICE_BM25F", "0", "retrieval", "use_bm25f_anchors", "false"),
    "L03": ("AELFRICE_BM25F_PER_FIELD", "1", "retrieval", "bm25f_per_field", "true"),
    "L04": ("AELFRICE_BFS", "1", "retrieval", "bfs_enabled", "true"),
    "L05": ("AELFRICE_HRR_STRUCTURAL", "0", "retrieval", "use_hrr_structural", "false"),
    "L06": ("AELFRICE_HRR_EXPAND", "1", None, None, None),
    "L07": ("AELFRICE_HEAT_KERNEL", "1", "retrieval", "use_heat_kernel", "true"),
    "L08": ("AELFRICE_TEMPORAL_SPINE", "0", "retrieval", "use_temporal_spine", "false"),
    "L09": ("AELFRICE_EXPLORATION", "1", "retrieval", "exploration_enabled", "true"),
    "L10": ("AELFRICE_FAN_EFFECT", "1", None, None, None),
    "L11": ("AELFRICE_NO_EXPANSION_GATE", "1", None, None, None),
    "L12": (
        None,
        None,
        "user_prompt_submit_hook",
        "prompt_shape_gate_enabled",
        "false",
    ),
    "L13": (
        None,
        None,
        "user_prompt_submit_hook",
        "conversation_aware_query_enabled",
        "false",
    ),
    "P01": (
        "AELFRICE_TYPE_AWARE_COMPRESSION",
        "0",
        "retrieval",
        "use_type_aware_compression",
        "false",
    ),
    "P02": (
        "AELFRICE_INTENTIONAL_CLUSTERING",
        "0",
        "retrieval",
        "use_intentional_clustering",
        "false",
    ),
    "P04": (
        "AELFRICE_ENTITY_PERSIST_DEMOTE",
        "0",
        "retrieval",
        "use_entity_persist_demote",
        "false",
    ),
    "P05": ("AELFRICE_SUPERSESSION_DEMOTE", "1", None, None, None),
    "P06": ("AELFRICE_ORIGIN_TIEBREAK", "1", None, None, None),
    "P07": ("AELFRICE_USE_GAMMA_POSTERIOR_TEMPERATURE", "1", None, None, None),
    "P08": ("AELFRICE_USE_ZETA_POSTERIOR_RERANK", "1", None, None, None),
    "P10": ("AELFRICE_PROVENANCE_RENDER", "1", "hook", "provenance_render", "true"),
    "P11": ("AELFRICE_BELIEF_CATEGORIES", "1", "belief_categories", "enabled", "true"),
    "P12": ("AELFRICE_TURN_DIFFERENTIAL", "1", None, None, None),
    "P13": (None, None, "user_prompt_submit_hook", "collapse_duplicate_hashes", "true"),
    "P14": (None, None, "cadence", "enabled", "true"),
    "P15": (
        "AELFRICE_CADENCE_SHADOW_MODE_ENABLED",
        "1",
        "cadence",
        "shadow_mode_enabled",
        "true",
    ),
    "P16": (
        "AELFRICE_PHANTOM_GENERATION",
        "1",
        "phantom_generation",
        "enabled",
        "true",
    ),
    "P17": ("AELFRICE_PHANTOM_PROMOTION", "1", "phantom_promotion", "enabled", "true"),
    "P18": (
        "AELFRICE_PHANTOM_AUTO_PROMOTE",
        "1",
        "phantom_promotion",
        "auto_promote",
        "true",
    ),
    "F01": (
        "AELFRICE_FEEDBACK_SENTIMENT_FROM_PROSE",
        "0",
        "feedback",
        "sentiment_from_prose",
        "false",
    ),
    "F02": (
        "AELFRICE_FEEDBACK_SENTIMENT_NEGATIVE",
        "1",
        "feedback",
        "sentiment_negative",
        "true",
    ),
    "F03": (
        "AELFRICE_IMPLICIT_FEEDBACK_ENQUEUE",
        "1",
        "implicit_feedback",
        "enqueue_on_retrieve",
        "true",
    ),
    "F04": ("AELFRICE_EXPOSURE_UPDATES_POSTERIOR", "1", None, None, None),
    "F05": ("AELFRICE_VALENCE_PROPAGATION", "0", None, None, None),
    "W01": (
        "AELFRICE_TEMPORAL_SPINE_WRITE",
        "0",
        "ingest",
        "write_temporal_spine",
        "false",
    ),
    "W02": (
        "AELFRICE_AUTO_RELATIONSHIPS",
        "1",
        "relationship_detector",
        "auto_detect",
        "true",
    ),
    "W03": (
        "AELFRICE_LOG_REWORDED_SUPPORT",
        "1",
        "ingest",
        "log_reworded_support",
        "true",
    ),
    "W04": ("AELFRICE_CAPTURE_PRINT_MODE", "1", "ingest", "capture_print_mode", "true"),
    "W05": ("AELFRICE_INGEST_STOP_FLUSH_TURNS", "0", None, None, None),
    "B02": ("AELFRICE_CORE_GATE_BACKGROUND", "0", "core_gate", "background", "false"),
    "B03": ("AELFRICE_CORE_GATE_SESSION_END", "1", "core_gate", "session_end", "true"),
    "B04": ("AELF_AUTOLOCK_CORRECTIONS", "1", None, None, None),
    "B05": ("AELF_NO_SIDECAR_WARM", "1", None, None, None),
    "B06": ("AELFRICE_WONDER_AUTOGC", "0", None, None, None),
    "B07": ("AELFRICE_SESSIONSTART_RECAP", "0", None, None, None),
    "G01": ("AELFRICE_HOOK_AUDIT", "0", "hook_audit", "enabled", "false"),
    "G02": ("AELFRICE_REBUILD_LOG", "0", "rebuild_log", "enabled", "false"),
    "G03": ("AELFRICE_FEED_LOG", "0", None, None, None),
}
for _i in range(1, 12):
    SWITCHES[f"C{_i:02d}"] = (
        f"AELFRICE_COUNTERS_K{_i:02d}",
        "0",
        "feature_counters",
        f"k{_i:02d}",
        "false",
    )
SWITCHES["C12"] = ("AELFRICE_COUNTERS_L15", "0", "feature_counters", "l15", "false")

# Rows DESIGN.md gives a switch for whose name neither DESIGN.md nor the
# repo docs give: the env name or the TOML key, as noted.
UNNAMED: dict[str, str] = {
    "L11": "TOML key expansion_gate_enabled has no documented section",
    "L16": "env name cited as retrieval.py:498 only",
    "L17": "env name cited as retrieval.py:535 only",
    "L18": "env name cited as retrieval.py:561 only",
    "P03": "env and TOML key cited as retrieval.py:361/:360 only",
    "P05": "TOML key cited as retrieval.py:288 only",
    "P07": "TOML key cited as retrieval.py:369 only",
    "P08": "TOML key cited as retrieval.py:381 only",
    "P14": "env name cited as cadence.py:88 only",
}
