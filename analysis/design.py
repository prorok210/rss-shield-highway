"""Completeness, policy identity, shared parsers and per-hypothesis row selection (protocol 7.9).

The IUT and the mixed models are only defined on the full design: every density, every rho level,
both modes and five trained units per cell, with the fixed scenario sets, consistent cross-cell
policy identity (Mode A preserves unit across rho within D; Mode B has a unique unit per
(D, rho, seed)), and without duplicate episodes.  This check runs before any IUT or model fit in
the main mode; --design pilot marks the output as diagnostic and skips completeness enforcement.

Input table validation is strictly separated from per-hypothesis row selection:
  * descriptive rho levels (0.1, 0.2 s) are allowed in the input table and kept in descriptive
    summaries (including H1 descriptive rows), while remaining strictly excluded from the H1a IUT
    (0.6, 1.0 s) and from primary H2 / H3 / control M5 / H2 secondary monotonicity analyses
    (0.4, 0.6, 1.0 s);
  * boolean flags (correct_start, crashed, h1_event) are parsed through one strict parser
    (`parse_bool`) shared by design validation and H1 calculations.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np

SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
EXPECTED_CHECKPOINT_RULE = "last_checkpoint_exact_budget_no_val_selection"


class DesignCompletenessError(ValueError):
    """The episode table does not satisfy the pre-registered design contract."""


@dataclass(frozen=True)
class DesignSpec:
    densities: tuple[int, ...] = (10, 25, 40)
    h1a_rhos: tuple[float, ...] = (0.6, 1.0)
    h23_rhos: tuple[float, ...] = (0.4, 0.6, 1.0)
    descriptive_rhos: tuple[float, ...] = (0.1, 0.2)
    h1a_arms: tuple[str, ...] = ("A", "B")
    b2_arm: str = "B2"
    n_units: int = 5
    common_scenarios: frozenset[int] = frozenset(range(100_000, 101_000))
    b2_scenarios: frozenset[int] = frozenset(range(100_000, 101_500))

    @classmethod
    def from_config(cls, config_path):
        """Build DesignSpec directly from configs/main_series.json so validator and scenario
        lists share a single pre-registered source of truth."""
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        test_cfg = cfg["scenario_sets"]["test"]
        c0 = int(test_cfg["common_start"])
        cc = int(test_cfg["common_count"])
        b0 = int(test_cfg["b2_start"])
        bc = int(test_cfg["b2_count"])
        common = frozenset(range(c0, c0 + cc))
        b2 = frozenset(range(b0, b0 + bc))
        if not common.issubset(b2):
            raise DesignCompletenessError(
                f"config common_scenarios ({c0}..{c0 + cc - 1}) must be a subset of "
                f"b2_scenarios ({b0}..{b0 + bc - 1})"
            )
        return cls(
            densities=tuple(int(d) for d in cfg["densities"]),
            h1a_rhos=tuple(float(r) for r in cfg["rhos_h1a"]),
            h23_rhos=tuple(float(r) for r in cfg["rhos_h23"]),
            descriptive_rhos=tuple(float(r) for r in cfg["rhos_descriptive"]),
            n_units=int(cfg["n_units"]),
            common_scenarios=common,
            b2_scenarios=b2,
        )


def parse_sha256(value, field="model_sha256"):
    """Strict 64-hex SHA-256 parser; rejects empty, non-string or malformed digests."""
    if not isinstance(value, str):
        raise DesignCompletenessError(f"cannot parse {field}={value!r} as SHA-256")
    s = value.strip()
    if not SHA256_RE.match(s):
        raise DesignCompletenessError(f"invalid SHA-256 digest for {field}={value!r}")
    return s.lower()


def normalize_mode(value):
    if value is None:
        return ""
    return str(value).strip()


def parse_rho(value):
    """Parse a rho cell into a canonical float rounded to 6 decimals, or None for empty/null."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise DesignCompletenessError(f"cannot parse rho={value!r}")
    s = str(value).strip()
    if s == "" or s.lower() in ("none", "null"):
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError) as exc:
        raise DesignCompletenessError(f"cannot parse rho={value!r}") from exc
    if not math.isfinite(fv):
        raise DesignCompletenessError(f"cannot parse rho={value!r}")
    return round(fv, 6)


_rho_key = parse_rho


def parse_bool(value, field="correct_start"):
    """Strict boolean parser shared by validation and H1 calculations.

    Matches rss_shield.accounting._parse_bool semantics: accepts bool / np.bool_, exact 0/1
    integers or finite floats, and case-insensitive strings '1'/'true'/'yes' vs '0'/'false'/'no'.
    Any other value raises DesignCompletenessError (a ValueError subclass).
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1):
            return bool(iv)
        raise DesignCompletenessError(f"cannot parse {field}={value!r}")
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if math.isfinite(fv) and fv in (0.0, 1.0):
            return bool(int(fv))
        raise DesignCompletenessError(f"cannot parse {field}={value!r}")
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("1", "true", "yes"):
            return True
        if s in ("0", "false", "no"):
            return False
        raise DesignCompletenessError(f"cannot parse {field}={value!r}")
    raise DesignCompletenessError(f"cannot parse {field}={value!r}")


_as_bool = parse_bool


def _parse_int(value, field):
    if isinstance(value, (bool, np.bool_)):
        raise DesignCompletenessError(f"cannot parse {field}={value!r}")
    try:
        fv = float(value)
    except (TypeError, ValueError) as exc:
        raise DesignCompletenessError(f"cannot parse {field}={value!r}") from exc
    if not math.isfinite(fv) or int(fv) != fv:
        raise DesignCompletenessError(f"cannot parse {field}={value!r}")
    return int(fv)


def _rho_set(rhos):
    return frozenset(round(float(r), 6) for r in rhos)


def _allowed_rhos(spec):
    return _rho_set((*spec.h1a_rhos, *spec.h23_rhos, *spec.descriptive_rhos))


def _allowed_modes(spec):
    return frozenset((*spec.h1a_arms, spec.b2_arm))


# ---------------------------------------------------------------------- per-hypothesis selectors
def select_h1a_rows(rows, spec=DesignSpec()):
    """Rows entering the H1a IUT decision: filtered arms (A, B) at rho in spec.h1a_rhos."""
    arms = set(spec.h1a_arms)
    rhos = _rho_set(spec.h1a_rhos)
    return [r for r in rows
            if normalize_mode(r.get("mode")) in arms and parse_rho(r.get("rho")) in rhos]


def select_h1b_rows(rows, spec=DesignSpec()):
    """Rows entering the H1b IUT decision: Baseline 2 (spec.b2_arm)."""
    return [r for r in rows if normalize_mode(r.get("mode")) == spec.b2_arm]


def select_h1_diff_rows(rows, spec=DesignSpec()):
    """Rows entering the paired descriptive difference CR_ego_op(Proposed B, rho) - CR_ego_op(B2)
    for rho in spec.h1a_rhos."""
    rhos = _rho_set(spec.h1a_rhos)
    out = []
    for r in rows:
        m = normalize_mode(r.get("mode"))
        if m == spec.b2_arm or (m == "B" and parse_rho(r.get("rho")) in rhos):
            out.append(r)
    return out


def select_h2_rows(rows, spec=DesignSpec(), *, rhos=None):
    """Rows entering H2 primary models (M1 v_eff, M2 N_exec) and H2 secondary contrasts / Page's
    test: Mode B at rho in spec.h23_rhos ({0.4, 0.6, 1.0} s; excludes descriptive 0.1 and 0.2 s)."""
    allowed = _rho_set(spec.h23_rhos if rhos is None else rhos)
    return [r for r in rows
            if normalize_mode(r.get("mode")) == "B" and parse_rho(r.get("rho")) in allowed]


def select_h3_rows(rows, spec=DesignSpec(), *, rhos=None):
    """Rows entering H3 primary models (M3 N_blocked, M4 P(block|attempt)) and control M5 (N_att):
    Modes A and B at rho in spec.h23_rhos ({0.4, 0.6, 1.0} s; excludes descriptive 0.1 and 0.2 s)."""
    arms = set(spec.h1a_arms)
    allowed = _rho_set(spec.h23_rhos if rhos is None else rhos)
    return [r for r in rows
            if normalize_mode(r.get("mode")) in arms and parse_rho(r.get("rho")) in allowed]


def select_descriptive_rows(rows, spec=DesignSpec()):
    """Rows entering descriptive reporting (all valid arms and rho levels, including 0.1 and 0.2 s)."""
    arms = set(spec.h1a_arms)
    all_rhos = _allowed_rhos(spec)
    out = []
    for r in rows:
        m = normalize_mode(r.get("mode"))
        if m == spec.b2_arm or (m in arms and parse_rho(r.get("rho")) in all_rhos):
            out.append(r)
    return out


# ---------------------------------------------------------------------- policy identity & completeness
def validate_policy_identity(rows, spec=DesignSpec(), *, require_model_hash=False):
    """Validate cross-cell identity of trained units across modes, densities, rho, unit_seed and
    model_sha256.

    Rules (protocol 7.1, 7.9):
      * unit must be non-empty and pairwise disjoint across modes (A, B, B2);
      * Mode A: each frozen Baseline 1 policy keeps the exact same unit (and exact same
        model_sha256 when hashes are present) across all rho within D; any descriptive rho cell
        for (A, D) may only use units from that (A, D) policy set; Mode A units are disjoint across
        different densities D;
      * Mode B: every unit uniquely denotes one training run and appears in strictly one (D, rho)
        cell across all present Mode B cells (primary and descriptive), with a distinct
        model_sha256 per (D, rho, seed);
      * Mode B2: every unit appears in strictly one density D;
      * when unit_seed is present, it must be present and non-empty on every row, and form a strict
        1-to-1 bijection with unit: (D, unit_seed) <-> unit for Mode A and B2, and
        (D, rho, unit_seed) <-> unit for Mode B;
      * when model_sha256 is present (or require_model_hash=True), every row must carry a valid
        64-hex SHA-256 digest forming a strict 1-to-1 bijection unit <-> model_sha256.
    """
    if not rows:
        raise DesignCompletenessError("empty episode table")

    allowed_modes = _allowed_modes(spec)
    allowed_rhos = _allowed_rhos(spec)
    h23_rhos = _rho_set(spec.h23_rhos)
    desc_rhos = _rho_set(spec.descriptive_rhos)
    allowed_densities = set(spec.densities)

    has_unit_seed = any("unit_seed" in r for r in rows)
    if has_unit_seed and not all("unit_seed" in r for r in rows):
        raise DesignCompletenessError("unit_seed column is missing on some rows")

    has_model_hash = any("model_sha256" in r for r in rows)
    if require_model_hash and not has_model_hash:
        raise DesignCompletenessError("missing required model_sha256 column")
    if has_model_hash and not all("model_sha256" in r for r in rows):
        raise DesignCompletenessError("model_sha256 column is missing on some rows")

    unit_modes = {}
    mode_a_by_D_rho = {}
    mode_a_unit_Ds = {}
    mode_b_by_D_rho = {}
    mode_b_unit_cells = {}
    b2_by_D = {}
    b2_unit_Ds = {}
    key_to_unit = {}
    unit_to_key = {}
    unit_to_hash = {}
    hash_to_unit = {}

    for r in rows:
        mode = normalize_mode(r.get("mode"))
        if mode not in allowed_modes:
            raise DesignCompletenessError(f"unexpected mode outside the design: {mode!r}")
        D = _parse_int(r.get("D"), "D")
        if D not in allowed_densities:
            raise DesignCompletenessError(f"unexpected density D outside the design: {D}")
        unit = "" if r.get("unit") is None else str(r.get("unit")).strip()
        if not unit:
            raise DesignCompletenessError(f"empty unit identifier for mode={mode}, D={D}")

        rho = None if mode == spec.b2_arm else parse_rho(r.get("rho"))
        if mode != spec.b2_arm and (rho is None or rho not in allowed_rhos):
            raise DesignCompletenessError(
                f"unexpected rho={r.get('rho')!r} for mode={mode}, D={D}")

        unit_modes.setdefault(unit, set()).add(mode)
        if mode == "A":
            mode_a_by_D_rho.setdefault((D, rho), set()).add(unit)
            mode_a_unit_Ds.setdefault(unit, set()).add(D)
        elif mode == "B":
            mode_b_by_D_rho.setdefault((D, rho), set()).add(unit)
            mode_b_unit_cells.setdefault(unit, set()).add((D, rho))
        elif mode == spec.b2_arm:
            b2_by_D.setdefault(D, set()).add(unit)
            b2_unit_Ds.setdefault(unit, set()).add(D)

        if has_unit_seed:
            raw_us = r.get("unit_seed")
            us = "" if raw_us is None else str(raw_us).strip()
            if not us:
                raise DesignCompletenessError(
                    f"empty unit_seed for mode={mode}, D={D}, rho={rho}, unit={unit!r}")
            run_key = (mode, D, rho, us) if mode == "B" else (mode, D, us)
            prev_u = key_to_unit.get(run_key)
            if prev_u is not None and prev_u != unit:
                raise DesignCompletenessError(
                    f"inconsistent unit for {run_key}: {prev_u!r} vs {unit!r}")
            key_to_unit[run_key] = unit
            prev_k = unit_to_key.get(unit)
            if prev_k is not None and prev_k != run_key:
                raise DesignCompletenessError(
                    f"unit {unit!r} maps to multiple training runs: {prev_k} vs {run_key}")
            unit_to_key[unit] = run_key

        if has_model_hash:
            sha = parse_sha256(r.get("model_sha256"), "model_sha256")
            prev_sha = unit_to_hash.get(unit)
            if prev_sha is not None and prev_sha != sha:
                raise DesignCompletenessError(
                    f"unit {unit!r} changed model_sha256 across rows: {prev_sha} vs {sha}")
            unit_to_hash[unit] = sha
            prev_unit = hash_to_unit.get(sha)
            if prev_unit is not None and prev_unit != unit:
                raise DesignCompletenessError(
                    f"model_sha256 {sha} is shared across distinct units {prev_unit!r} and {unit!r}")
            hash_to_unit[sha] = unit

    for unit, modes in sorted(unit_modes.items()):
        if len(modes) > 1:
            raise DesignCompletenessError(
                f"unit {unit!r} is shared across multiple modes: {sorted(modes)}")

    for unit, ds in sorted(mode_a_unit_Ds.items()):
        if len(ds) > 1:
            raise DesignCompletenessError(
                f"Mode A unit {unit!r} is shared across densities {sorted(ds)}")

    mode_a_densities = sorted({d for d, _ in mode_a_by_D_rho})
    for D in mode_a_densities:
        prim_rhos = sorted(r for d, r in mode_a_by_D_rho if d == D and r in h23_rhos)
        desc_present = sorted(r for d, r in mode_a_by_D_rho if d == D and r in desc_rhos)
        if prim_rhos:
            ref_rho = prim_rhos[0]
            ref_units = mode_a_by_D_rho[(D, ref_rho)]
            if spec.n_units is not None and len(ref_units) != spec.n_units:
                raise DesignCompletenessError(
                    f"Mode A (D={D}, rho={ref_rho}): {len(ref_units)} unit(s), expected {spec.n_units}")
            for r in prim_rhos[1:]:
                got = mode_a_by_D_rho[(D, r)]
                if got != ref_units:
                    raise DesignCompletenessError(
                        f"Mode A policy units for D={D} changed across rho: "
                        f"rho={ref_rho} has {sorted(ref_units)}, rho={r} has {sorted(got)}")
            for r in desc_present:
                extra = mode_a_by_D_rho[(D, r)] - ref_units
                if extra:
                    raise DesignCompletenessError(
                        f"Mode A descriptive cell (D={D}, rho={r}) has unit(s) {sorted(extra)} "
                        f"outside the frozen Mode A policy set {sorted(ref_units)}")
        elif desc_present:
            ref_rho = desc_present[0]
            ref_units = mode_a_by_D_rho[(D, ref_rho)]
            for r in desc_present[1:]:
                if mode_a_by_D_rho[(D, r)] != ref_units:
                    raise DesignCompletenessError(
                        f"Mode A descriptive policy units for D={D} changed across rho: "
                        f"rho={ref_rho} vs rho={r}")

    for unit, cells in sorted(mode_b_unit_cells.items()):
        if len(cells) > 1:
            raise DesignCompletenessError(
                f"Mode B unit {unit!r} is reused across multiple (D, rho) cells: {sorted(cells)}")

    if spec.n_units is not None:
        for (D, rho), units in sorted(mode_b_by_D_rho.items()):
            if rho in h23_rhos and len(units) != spec.n_units:
                raise DesignCompletenessError(
                    f"Mode B (D={D}, rho={rho}): {len(units)} unit(s), expected {spec.n_units}")

    for unit, ds in sorted(b2_unit_Ds.items()):
        if len(ds) > 1:
            raise DesignCompletenessError(
                f"Mode {spec.b2_arm} unit {unit!r} is shared across densities {sorted(ds)}")

    if spec.n_units is not None:
        for D, units in sorted(b2_by_D.items()):
            if len(units) != spec.n_units:
                raise DesignCompletenessError(
                    f"Mode {spec.b2_arm} (D={D}): {len(units)} unit(s), expected {spec.n_units}")

    return None


def _check_group(by_cell, label, expected, scenarios, n_units):
    present = {(c[0], c[1], c[2]) for c in by_cell if (c[0], c[1], c[2]) in expected}
    missing = sorted(expected - present)
    if missing:
        raise DesignCompletenessError(
            f"missing {len(missing)} {label} cell(s), e.g. {missing[:3]}")
    for key in sorted(expected):
        cell_units = {c[3] for c in by_cell if (c[0], c[1], c[2]) == key}
        if len(cell_units) != n_units:
            raise DesignCompletenessError(
                f"{label} {key}: {len(cell_units)} unit(s), expected {n_units}")
        for unit in sorted(cell_units):
            if by_cell[(key[0], key[1], key[2], unit)] != set(scenarios):
                raise DesignCompletenessError(
                    f"{label} {(key[0], key[1], key[2], unit)}: scenario set differs from "
                    f"the fixed set of {len(scenarios)}")


def validate_design_completeness(rows, spec=DesignSpec()):
    """Raise DesignCompletenessError unless every pre-registered cell, scenario set, boolean flag,
    and cross-cell policy identity invariant holds.

    Descriptive rho levels (spec.descriptive_rhos, default (0.1, 0.2)) are optional in the input
    table; when present they are checked for duplicates, strict boolean parsing, correct_start
    consistency and Mode A/B policy identity, and are excluded from H1a / H2 / H3 by the explicit
    per-hypothesis selectors.  The rho of Baseline 2 is ignored (classified once at rho_ref = 1.0 s).
    """
    if not rows:
        raise DesignCompletenessError("empty episode table")

    allowed_modes = _allowed_modes(spec)
    allowed_densities = set(spec.densities)
    allowed_rhos = _allowed_rhos(spec)

    by_cell = {}
    valid_start = {}

    for r in rows:
        mode = normalize_mode(r.get("mode"))
        if mode not in allowed_modes:
            raise DesignCompletenessError(
                f"unexpected mode outside the design: {mode!r}")
        D = _parse_int(r.get("D"), "D")
        if D not in allowed_densities:
            raise DesignCompletenessError(
                f"unexpected density D outside the design: {[D]}")
        unit = "" if r.get("unit") is None else str(r.get("unit")).strip()
        if not unit:
            raise DesignCompletenessError(
                f"empty unit identifier for mode={mode}, D={D}")
        seed = _parse_int(r.get("episode_seed"), "episode_seed")
        rho = None if mode == spec.b2_arm else parse_rho(r.get("rho"))
        if mode != spec.b2_arm and (rho is None or rho not in allowed_rhos):
            raise DesignCompletenessError(
                f"unexpected rho={r.get('rho')!r} outside the design for mode={mode}")

        cell = (mode, D, rho, unit)
        episodes = by_cell.setdefault(cell, set())
        if seed in episodes:
            raise DesignCompletenessError(
                f"duplicate row for cell={cell}, episode_seed={seed}")
        episodes.add(seed)

        if "correct_start" not in r:
            raise DesignCompletenessError(
                f"missing correct_start for cell={cell}, episode_seed={seed}")
        vs = parse_bool(r["correct_start"], "correct_start")
        key = (D, seed)
        if key in valid_start and valid_start[key] != vs:
            raise DesignCompletenessError(
                f"inconsistent correct_start for (D={D}, episode_seed={seed}) across cells")
        valid_start[key] = vs

        if "h1_event" in r:
            parse_bool(r["h1_event"], "h1_event")
        if "crashed" in r:
            parse_bool(r["crashed"], "crashed")

    common = {(m, D, round(float(rho), 6)) for m in spec.h1a_arms for D in spec.densities
              for rho in spec.h1a_rhos}
    _check_group(by_cell, "H1a", common, spec.common_scenarios, spec.n_units)

    h1b = {(spec.b2_arm, D, None) for D in spec.densities}
    _check_group(by_cell, "H1b", h1b, spec.b2_scenarios, spec.n_units)

    h23 = {(m, D, round(float(rho), 6)) for m in spec.h1a_arms for D in spec.densities
           for rho in spec.h23_rhos}
    _check_group(by_cell, "H2/H3", h23, spec.common_scenarios, spec.n_units)

    # Optional descriptive rho rows (0.1, 0.2 s) must never smuggle post-hoc seeds outside common_scenarios
    desc_set = _rho_set(spec.descriptive_rhos)
    allowed_common = set(spec.common_scenarios)
    for (mode, D, rho, unit), seeds in sorted(by_cell.items()):
        if mode != spec.b2_arm and rho in desc_set and not seeds.issubset(allowed_common):
            extra = sorted(seeds - allowed_common)
            raise DesignCompletenessError(
                f"descriptive cell {(mode, D, rho, unit)} contains post-hoc episode_seed(s) "
                f"outside common_scenarios: {extra[:5]}"
            )

    validate_policy_identity(rows, spec)
    return None


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _npz_weights_sha256(path):
    """Recompute deterministic Q-network tensor SHA-256 directly from a saved .npz checkpoint."""
    with np.load(path) as data:
        q_keys = sorted(
            (k for k in data.files if k.startswith("q") and k[1:].isdigit()),
            key=lambda k: int(k[1:]),
        )
        if not q_keys:
            raise DesignCompletenessError(f"checkpoint {path} contains no Q-network weight arrays (q0..)")
        h = hashlib.sha256()
        for idx, k in enumerate(q_keys):
            arr = np.ascontiguousarray(np.asarray(data[k], dtype="<f8"))
            h.update(f"q{idx}:{arr.shape}:".encode("ascii"))
            h.update(arr.tobytes())
        return h.hexdigest()


def _validate_relative_checkpoint_path(cpath, unit):
    p = Path(cpath)
    if p.is_absolute() or ".." in p.parts:
        raise DesignCompletenessError(
            f"manifest unit {unit!r}: checkpoint_path must be a relative path inside run_root, got {cpath!r}"
        )
    return p


def validate_model_manifest(rows, manifest, spec=DesignSpec(), *, run_root=None, verify_files=False,
                            expected_config_sha256=None, expected_budget_steps=None,
                            require_complete_manifest=False):
    """Verify that every evaluated episode row binds to a valid last-checkpoint model hash in
    `manifest.json` and obeys physical weight reuse/independence and uniform-budget rules:
      * uniform `budget_steps` across the entire manifest (prevents selective budget increases)
        and exact last-checkpoint completion (`actual_steps == budget_steps`) under
        `checkpoint_rule == EXPECTED_CHECKPOINT_RULE`;
      * optional `expected_config_sha256` and `expected_budget_steps` consistency with config;
      * unique `unit`, unique `checkpoint_path`, unique `model_sha256`, unique `weights_sha256`,
        and unique `(arm, D, rho_train, unit_seed)` across all models in the manifest;
      * Mode A: each frozen Baseline 1 checkpoint (`arm='B1'`, `rho_train=None`) is reused
        identically (same `checkpoint_path`, `model_sha256`, `weights_sha256`) across all
        evaluated rho for its `(D, unit_seed)`;
      * Mode B: every `(D, rho, unit_seed)` uses a separate training run (`arm='B'`,
        `rho_train == rho`) with its own distinct `checkpoint_path`, `model_sha256`, and
        `weights_sha256`;
      * Baseline 2: every `(D, unit_seed)` uses a dedicated run (`arm='B2'`, `rho_train=None`);
      * optionally (`verify_files=True`), disk `.npz` files inside `run_root` (no path traversal)
        are re-hashed (file SHA-256 and, for `.npz` zip archives, tensor `weights_sha256`).
    """
    if not isinstance(manifest, dict) or not manifest.get("models"):
        raise DesignCompletenessError("manifest must be a dict with a non-empty 'models' list")
    if manifest.get("checkpoint_rule") != EXPECTED_CHECKPOINT_RULE:
        raise DesignCompletenessError(
            f"manifest checkpoint_rule={manifest.get('checkpoint_rule')!r}, "
            f"expected {EXPECTED_CHECKPOINT_RULE!r}"
        )

    manifest_budget = _parse_int(manifest.get("budget_steps"), "manifest.budget_steps")
    if manifest_budget <= 0:
        raise DesignCompletenessError(
            f"manifest budget_steps must be positive, got {manifest_budget}"
        )
    if expected_budget_steps is not None and manifest_budget != int(expected_budget_steps):
        raise DesignCompletenessError(
            f"manifest budget_steps={manifest_budget} != expected config budget_steps={int(expected_budget_steps)}"
        )

    if expected_config_sha256 is not None:
        exp_cfg_sha = parse_sha256(expected_config_sha256, "expected_config_sha256")
        got_cfg_sha = parse_sha256(manifest.get("config_sha256"), "manifest.config_sha256")
        if got_cfg_sha != exp_cfg_sha:
            raise DesignCompletenessError(
                f"manifest config_sha256={got_cfg_sha} != expected config SHA-256 {exp_cfg_sha}"
            )

    verified_gate = None
    if "pre_series_gate" in manifest:
        gate = manifest["pre_series_gate"]
        if not isinstance(gate, dict):
            raise DesignCompletenessError(
                f"manifest pre_series_gate must be a dict, got {type(gate).__name__}"
            )
        if gate.get("passed") is not True:
            raise DesignCompletenessError(
                f"manifest pre_series_gate.passed={gate.get('passed')!r} != True"
            )
        g_mode = str(gate.get("mode", "")).strip()
        if g_mode not in ("require_probe_pass", "approved_fixed_budget_revision"):
            raise DesignCompletenessError(
                f"manifest pre_series_gate has invalid mode={g_mode!r}"
            )
        if gate.get("budget_steps") is not None:
            g_budget = _parse_int(gate["budget_steps"], "manifest.pre_series_gate.budget_steps")
            if g_budget != manifest_budget:
                raise DesignCompletenessError(
                    f"manifest pre_series_gate.budget_steps={g_budget} != manifest budget_steps={manifest_budget}"
                )
        g_sha = None
        if gate.get("probe_summary_sha256") is not None:
            g_sha = parse_sha256(gate["probe_summary_sha256"], "manifest.pre_series_gate.probe_summary_sha256")
        verified_gate = {
            "mode": g_mode,
            "passed": True,
            "gate_verdict": gate.get("gate_verdict"),
            "convergence_claim": gate.get("convergence_claim"),
            "terminal_stability_verified": gate.get("terminal_stability_verified"),
            "probe_summary_sha256": g_sha,
        }

    n_models = len(manifest["models"])
    if manifest.get("total_completed_runs") is not None:
        tot_comp = _parse_int(manifest["total_completed_runs"], "manifest.total_completed_runs")
        if tot_comp != n_models:
            raise DesignCompletenessError(
                f"manifest total_completed_runs={tot_comp} != len(models)={n_models}"
            )
    if manifest.get("total_expected_runs") is not None:
        tot_exp = _parse_int(manifest["total_expected_runs"], "manifest.total_expected_runs")
        if n_models > tot_exp:
            raise DesignCompletenessError(
                f"manifest has {n_models} models exceeding total_expected_runs={tot_exp}"
            )
        if (require_complete_manifest or spec.n_units is not None) and n_models != tot_exp:
            raise DesignCompletenessError(
                f"incomplete manifest: {n_models}/{tot_exp} completed runs"
            )

    validate_policy_identity(rows, spec, require_model_hash=True)

    by_unit = {}
    seen_hashes = set()
    seen_weights_hashes = set()
    seen_paths = set()
    for rec in manifest["models"]:
        unit = "" if rec.get("unit") is None else str(rec["unit"]).strip()
        if not unit:
            raise DesignCompletenessError("manifest model entry has empty unit")
        if unit in by_unit:
            raise DesignCompletenessError(f"duplicate unit {unit!r} in manifest")
        if rec.get("checkpoint_rule") != EXPECTED_CHECKPOINT_RULE:
            raise DesignCompletenessError(
                f"manifest unit {unit!r}: checkpoint_rule={rec.get('checkpoint_rule')!r}, "
                f"expected {EXPECTED_CHECKPOINT_RULE!r}"
            )
        budget = _parse_int(rec.get("budget_steps"), "budget_steps")
        actual = _parse_int(rec.get("actual_steps"), "actual_steps")
        if budget != manifest_budget:
            raise DesignCompletenessError(
                f"manifest unit {unit!r}: non-uniform budget_steps={budget} != "
                f"manifest budget_steps={manifest_budget} (selective budget increase is forbidden)"
            )
        if actual != budget:
            raise DesignCompletenessError(
                f"manifest unit {unit!r}: actual_steps={actual} != budget_steps={budget}"
            )
        raw_us_rec = rec.get("unit_seed")
        us_rec = "" if raw_us_rec is None else str(raw_us_rec).strip()
        if not us_rec:
            raise DesignCompletenessError(f"manifest unit {unit!r} has empty unit_seed")

        sha = parse_sha256(rec.get("model_sha256"), "model_sha256")
        if sha in seen_hashes:
            raise DesignCompletenessError(f"duplicate model_sha256 {sha} in manifest")
        seen_hashes.add(sha)

        wsha_raw = rec.get("weights_sha256")
        wsha_norm = ""
        if wsha_raw is not None and str(wsha_raw).strip() != "":
            wsha_norm = parse_sha256(wsha_raw, "weights_sha256")
            if wsha_norm in seen_weights_hashes:
                raise DesignCompletenessError(
                    f"duplicate weights_sha256 {wsha_norm} across distinct models in manifest (unit {unit!r})"
                )
            seen_weights_hashes.add(wsha_norm)

        cpath = "" if rec.get("checkpoint_path") is None else str(rec["checkpoint_path"]).strip()
        if not cpath:
            raise DesignCompletenessError(f"manifest unit {unit!r} has empty checkpoint_path")
        _validate_relative_checkpoint_path(cpath, unit)
        if cpath in seen_paths:
            raise DesignCompletenessError(f"duplicate checkpoint_path {cpath!r} in manifest")
        seen_paths.add(cpath)
        by_unit[unit] = dict(rec, model_sha256=sha, weights_sha256=wsha_norm or rec.get("weights_sha256"))

    referenced_units = {}
    referenced_modes = {}
    mode_a_hashes_by_D_seed = {}
    mode_b_hashes = set()
    b2_hashes = set()
    for r in rows:
        mode = normalize_mode(r.get("mode"))
        D = _parse_int(r.get("D"), "D")
        rho = None if mode == spec.b2_arm else parse_rho(r.get("rho"))
        unit = str(r.get("unit")).strip()
        sha = parse_sha256(r.get("model_sha256"), "model_sha256")

        rec = by_unit.get(unit)
        if rec is None:
            raise DesignCompletenessError(f"unit {unit!r} in episodes table not found in manifest")
        if rec["model_sha256"] != sha:
            raise DesignCompletenessError(
                f"unit {unit!r}: episode model_sha256={sha} != manifest {rec['model_sha256']}"
            )
        if _parse_int(rec.get("D"), "manifest.D") != D:
            raise DesignCompletenessError(
                f"unit {unit!r}: episode D={D} != manifest D={rec.get('D')}"
            )
        if "unit_seed" in r:
            us = "" if r.get("unit_seed") is None else str(r["unit_seed"]).strip()
            if str(rec.get("unit_seed")).strip() != us:
                raise DesignCompletenessError(
                    f"unit {unit!r}: episode unit_seed={us!r} != manifest {rec.get('unit_seed')!r}"
                )
        if "weights_sha256" in r:
            raw_rw = "" if r.get("weights_sha256") is None else str(r["weights_sha256"]).strip()
            manifest_w = "" if rec.get("weights_sha256") is None else str(rec["weights_sha256"]).strip().lower()
            if raw_rw == "":
                if manifest_w:
                    raise DesignCompletenessError(
                        f"unit {unit!r}: empty episode weights_sha256 while manifest records {manifest_w}"
                    )
            else:
                rw = parse_sha256(raw_rw, "weights_sha256")
                if manifest_w and rw != manifest_w:
                    raise DesignCompletenessError(
                        f"unit {unit!r}: episode weights_sha256={rw} != manifest {manifest_w}"
                    )
        if "model_id" in r:
            raw_mid = "" if r.get("model_id") is None else str(r["model_id"]).strip()
            manifest_mid = str(rec.get("model_id", "")).strip()
            if raw_mid != manifest_mid:
                raise DesignCompletenessError(
                    f"unit {unit!r}: episode model_id={raw_mid!r} != manifest {manifest_mid!r}"
                )
        if "checkpoint_path" in r:
            raw_cp = "" if r.get("checkpoint_path") is None else str(r["checkpoint_path"]).strip()
            manifest_cp = str(rec.get("checkpoint_path", "")).strip()
            if raw_cp != manifest_cp:
                raise DesignCompletenessError(
                    f"unit {unit!r}: episode checkpoint_path={raw_cp!r} != manifest {manifest_cp!r}"
                )

        arm = str(rec.get("arm", "")).strip()
        rho_train = parse_rho(rec.get("rho_train"))
        if mode == "A":
            if arm != "B1" or rho_train is not None:
                raise DesignCompletenessError(
                    f"Mode A unit {unit!r} must reference a frozen Baseline 1 checkpoint "
                    f"(arm='B1', rho_train=None), got arm={arm!r}, rho_train={rho_train!r}"
                )
            key = (D, str(rec.get("unit_seed")).strip())
            mode_a_hashes_by_D_seed.setdefault(key, set()).add(sha)
        elif mode == "B":
            if arm != "B" or rho_train != rho:
                raise DesignCompletenessError(
                    f"Mode B unit {unit!r} (rho={rho}) must reference a Mode B run trained at "
                    f"that exact rho, got arm={arm!r}, rho_train={rho_train!r}"
                )
            mode_b_hashes.add(sha)
        elif mode == spec.b2_arm:
            if arm != spec.b2_arm or rho_train is not None:
                raise DesignCompletenessError(
                    f"Mode {spec.b2_arm} unit {unit!r} must reference arm={spec.b2_arm!r}, "
                    f"rho_train=None, got arm={arm!r}, rho_train={rho_train!r}"
                )
            b2_hashes.add(sha)
        referenced_units[unit] = rec
        referenced_modes[unit] = mode

    for key, hashes in sorted(mode_a_hashes_by_D_seed.items()):
        if len(hashes) != 1:
            raise DesignCompletenessError(
                f"Mode A (D, seed)={key} used multiple checkpoints across rho: {sorted(hashes)}"
            )

    seen_run_keys = set()
    for unit, rec in sorted(by_unit.items()):
        run_key = (
            str(rec.get("arm", "")).strip(),
            _parse_int(rec.get("D"), "manifest.D"),
            parse_rho(rec.get("rho_train")),
            str(rec.get("unit_seed", "")).strip(),
        )
        if run_key in seen_run_keys:
            raise DesignCompletenessError(
                f"duplicate training run key {run_key} in manifest (unit {unit!r})"
            )
        seen_run_keys.add(run_key)

    files_verified = 0
    weights_verified = 0
    if verify_files:
        if run_root is None:
            raise DesignCompletenessError("verify_files=True requires run_root")
        root_resolved = Path(run_root).resolve()
        for unit, rec in sorted(referenced_units.items()):
            rel_path = _validate_relative_checkpoint_path(rec["checkpoint_path"], unit)
            ckpt = (root_resolved / rel_path).resolve()
            if not ckpt.is_relative_to(root_resolved):
                raise DesignCompletenessError(
                    f"manifest checkpoint for unit {unit!r} escapes run_root: {rec['checkpoint_path']!r}"
                )
            if not ckpt.exists():
                raise DesignCompletenessError(
                    f"manifest checkpoint for unit {unit!r} missing on disk: {ckpt}"
                )
            disk_sha = _file_sha256(ckpt)
            if disk_sha != rec["model_sha256"]:
                raise DesignCompletenessError(
                    f"on-disk SHA-256 mismatch for unit {unit!r} ({ckpt}): "
                    f"{disk_sha} != manifest {rec['model_sha256']}"
                )
            files_verified += 1
            manifest_w = "" if rec.get("weights_sha256") is None else str(rec["weights_sha256"]).strip().lower()
            if manifest_w and zipfile.is_zipfile(ckpt):
                disk_wsha = _npz_weights_sha256(ckpt)
                if disk_wsha != manifest_w:
                    raise DesignCompletenessError(
                        f"on-disk Q-network weights_sha256 mismatch for unit {unit!r} ({ckpt}): "
                        f"{disk_wsha} != manifest {manifest_w}"
                    )
                weights_verified += 1

    unit_bindings = [
        {
            "unit": unit,
            "mode": referenced_modes[unit],
            "arm": str(rec.get("arm", "")).strip(),
            "D": _parse_int(rec.get("D"), "manifest.D"),
            "rho_train": parse_rho(rec.get("rho_train")),
            "unit_seed": str(rec.get("unit_seed", "")).strip(),
            "model_id": str(rec.get("model_id", "")).strip(),
            "checkpoint_path": str(rec.get("checkpoint_path", "")).strip(),
            "model_sha256": rec["model_sha256"],
            "weights_sha256": str(rec.get("weights_sha256") or "").strip().lower(),
            "budget_steps": _parse_int(rec.get("budget_steps"), "budget_steps"),
            "actual_steps": _parse_int(rec.get("actual_steps"), "actual_steps"),
        }
        for unit, rec in sorted(
            referenced_units.items(),
            key=lambda kv: (
                referenced_modes[kv[0]],
                _parse_int(kv[1].get("D"), "manifest.D"),
                -1.0 if parse_rho(kv[1].get("rho_train")) is None else parse_rho(kv[1].get("rho_train")),
                kv[0],
            ),
        )
    ]

    return {
        "verified": True,
        "checkpoint_rule": manifest["checkpoint_rule"],
        "budget_steps": manifest_budget,
        "config_sha256": manifest.get("config_sha256"),
        "git_commit": (manifest.get("git") or {}).get("commit"),
        "pre_series_gate": verified_gate,
        "n_units_verified": len(referenced_units),
        "mode_a_unique_hashes": len({next(iter(h)) for h in mode_a_hashes_by_D_seed.values()}),
        "mode_b_unique_hashes": len(mode_b_hashes),
        "b2_unique_hashes": len(b2_hashes),
        "files_verified": files_verified,
        "weights_verified": weights_verified,
        "unit_bindings": unit_bindings,
    }
