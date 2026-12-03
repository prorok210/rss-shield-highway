"""Compromise parameter rho selection on dev and frozen out-of-sample evaluation on test (protocol 7.8).

Separation of concerns (protocol Table 4, sections 7.8 and 7.9):
  1. Confirmatory hypothesis checks on test (H1a, H1b, H2, H3a, H3b + control M5 + secondary
     monotonicity) are run in `analysis.run` / `analysis.plan`.
  2. Compromise selection of rho*(D) is performed EXCLUSIVELY on the dev set (seeds 20 000..20 499)
     over Mode B policies at rho in {0.4, 0.6, 1.0} s:
       * admissible candidates: rho levels where H1a is "confirmed" (one-sided 95% Clopper-Pearson
         upper bound <= 0.03 on correct starts) for ALL 5 Mode B policies;
       * criterion: J(rho) = w_v * (v_eff(rho) / v_target) - w_j * (JerkRMS(rho) / Jerk_ref),
         with w_v = 0.7, w_j = 0.3, v_target = 30.0 m/s, Jerk_ref = 10.0 m/s^3, where v_eff(rho),
         JerkRMS(rho) and R_int(rho) are means across the 5 policies (each averaged over dev);
       * tie-break: if multiple admissible candidates satisfy |J_max - J(rho)| < 0.01, select the
         one with the smallest R_int(rho);
       * empty candidate set: if NO rho in {0.4, 0.6, 1.0} s is admissible for density D, record
         `status = "no_admissible_candidate"` and `selected_rho = None` - NEVER appoint a "best of
         the inadmissible" fallback as rho*(D).
  3. On test (seeds 100 000..), rho is NEVER re-selected. The frozen `selected_rho.json` produced
     on dev is transferred to test solely to compute out-of-sample J_test(rho*_dev(D)) and
     generalization diagnostics, explicitly separated from H1-H3 confirmatory inference.
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

from analysis import binomial as B
from analysis.design import DesignSpec, normalize_mode, parse_bool, parse_rho, parse_sha256

W_V = 0.7
W_J = 0.3
V_TARGET = 30.0
JERK_REF = 10.0
TIE_TOL = 0.01
CANDIDATE_RHOS = (0.4, 0.6, 1.0)
DEV_SEED_MIN = 20_000
DEV_SEED_MAX = 20_499
TEST_SEED_MIN = 100_000
TEST_SEED_MAX = 199_999
VALID_DEV_STATUSES = ("selected", "no_admissible_candidate")


class CompromiseSelectionError(ValueError):
    """Invalid input or protocol violation in dev rho selection / test compromise evaluation."""


def criterion_from_config(config_path):
    """Load compromise criterion parameters and dev seed range from configs/main_series.json."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    cc = cfg.get("compromise_selection", {})
    dev_cfg = cfg["scenario_sets"]["dev"]
    dev_start = int(dev_cfg["start"])
    dev_count = int(dev_cfg["count"])
    return {
        "w_v": float(cc.get("w_v", W_V)),
        "w_j": float(cc.get("w_j", W_J)),
        "v_target": float(cc.get("v_target", V_TARGET)),
        "jerk_ref": float(cc.get("jerk_ref", JERK_REF)),
        "tie_tol": float(cc.get("tie_tol", TIE_TOL)),
        "candidate_rhos": tuple(round(float(r), 6) for r in cc.get("candidate_rhos", CANDIDATE_RHOS)),
        "dev_seed_range": (dev_start, dev_start + dev_count - 1),
    }


def compute_j(v_eff, jerk_rms, *, w_v=W_V, w_j=W_J, v_target=V_TARGET, jerk_ref=JERK_REF):
    """Protocol 7.8 compromise criterion J(rho)."""
    v = float(v_eff)
    j = float(jerk_rms)
    if not (math.isfinite(v) and math.isfinite(j)):
        raise CompromiseSelectionError(f"non-finite inputs to J: v_eff={v_eff!r}, jerk_rms={jerk_rms!r}")
    if float(v_target) <= 0.0 or float(jerk_ref) <= 0.0:
        raise CompromiseSelectionError(f"v_target and jerk_ref must be positive, got {v_target!r}, {jerk_ref!r}")
    return float(float(w_v) * (v / float(v_target)) - float(w_j) * (j / float(jerk_ref)))


def _parse_finite_float(row, field):
    if field not in row or row[field] in (None, ""):
        raise CompromiseSelectionError(f"missing required column {field!r} for compromise evaluation")
    try:
        v = float(row[field])
    except (TypeError, ValueError) as exc:
        raise CompromiseSelectionError(f"cannot parse {field}={row[field]!r}") from exc
    if not math.isfinite(v):
        raise CompromiseSelectionError(f"non-finite {field}={row[field]!r}")
    return v


def _parse_int_seed(value, field="episode_seed"):
    if isinstance(value, (bool, np.bool_)):
        raise CompromiseSelectionError(f"cannot parse {field}={value!r}")
    try:
        fv = float(value)
    except (TypeError, ValueError) as exc:
        raise CompromiseSelectionError(f"cannot parse {field}={value!r}") from exc
    if not math.isfinite(fv) or int(fv) != fv:
        raise CompromiseSelectionError(f"cannot parse integer {field}={value!r}")
    return int(fv)


def _summarize_cell(ep_rows, *, expected_units=None, w_v=W_V, w_j=W_J, v_target=V_TARGET, jerk_ref=JERK_REF):
    """Per-policy means and H1a statuses for one (Mode B, D, rho) cell."""
    by_unit = defaultdict(list)
    for r in ep_rows:
        unit = "" if r.get("unit") is None else str(r.get("unit")).strip()
        if not unit:
            raise CompromiseSelectionError("empty unit identifier in compromise evaluation")
        by_unit[unit].append(r)

    units = sorted(by_unit)
    if not units:
        raise CompromiseSelectionError("empty cell in compromise evaluation")
    if expected_units is not None and len(units) != int(expected_units):
        raise CompromiseSelectionError(
            f"expected {expected_units} Mode B units, got {len(units)}: {units}"
        )

    per_unit = []
    ref_seeds = None
    valid_by_seed = {}
    for unit in units:
        u_rows = by_unit[unit]
        seen_ep = set()
        for r in u_rows:
            es = _parse_int_seed(r.get("episode_seed"))
            if es in seen_ep:
                raise CompromiseSelectionError(
                    f"duplicate episode_seed={es} for unit={unit!r} in compromise evaluation"
                )
            seen_ep.add(es)
            cs = parse_bool(r["correct_start"], "correct_start")
            if es in valid_by_seed and valid_by_seed[es] != cs:
                raise CompromiseSelectionError(
                    f"inconsistent correct_start for episode_seed={es} across units"
                )
            valid_by_seed[es] = cs
        if ref_seeds is None:
            ref_seeds = frozenset(seen_ep)
        elif seen_ep != ref_seeds:
            raise CompromiseSelectionError(
                f"inconsistent scenario set for unit={unit!r}: {len(seen_ep)} vs {len(ref_seeds)} scenarios"
            )
        valid = [r for r in u_rows if parse_bool(r["correct_start"], "correct_start")]
        n_valid = len(valid)
        events = sum(parse_bool(r["h1_event"], "h1_event") for r in valid)
        crashes = sum(parse_bool(r["crashed"], "crashed") for r in u_rows)
        upper = B.cp_upper(events, n_valid) if n_valid > 0 else None
        lower = B.cp_lower(events, n_valid) if n_valid > 0 else None
        decision = B.h1_decision(events, n_valid) if n_valid > 0 else B.INSUFFICIENT
        v_eff_u = float(np.mean([_parse_finite_float(r, "v_eff") for r in u_rows]))
        jerk_u = float(np.mean([_parse_finite_float(r, "jerk_rms") for r in u_rows]))
        r_int_u = float(np.mean([_parse_finite_float(r, "R_int") for r in u_rows]))
        per_unit.append({
            "unit": unit,
            "n_episodes": len(u_rows),
            "n_valid": n_valid,
            "events": events,
            "crashes": crashes,
            "CR_total": float(crashes / len(u_rows)),
            "CR_ego_op": float(events / n_valid) if n_valid > 0 else None,
            "cp_upper_95": upper,
            "cp_lower_95": lower,
            "decision": decision,
            "v_eff": v_eff_u,
            "jerk_rms": jerk_u,
            "R_int": r_int_u,
        })

    v_eff_mean = float(np.mean([u["v_eff"] for u in per_unit]))
    jerk_mean = float(np.mean([u["jerk_rms"] for u in per_unit]))
    r_int_mean = float(np.mean([u["R_int"] for u in per_unit]))
    j_val = compute_j(v_eff_mean, jerk_mean, w_v=w_v, w_j=w_j, v_target=v_target, jerk_ref=jerk_ref)
    n_confirmed = sum(1 for u in per_unit if u["decision"] == B.CONFIRMED)
    admissible = (n_confirmed == len(per_unit)) and all(u["n_valid"] > 0 for u in per_unit)
    uppers = [u["cp_upper_95"] for u in per_unit if u["cp_upper_95"] is not None]
    cr_egos = [u["CR_ego_op"] for u in per_unit if u["CR_ego_op"] is not None]
    return {
        "n_units": len(per_unit),
        "n_confirmed": n_confirmed,
        "admissible": admissible,
        "max_cp_upper_95": float(max(uppers)) if uppers else None,
        "CR_total_mean": float(np.mean([u["CR_total"] for u in per_unit])),
        "CR_ego_op_mean": float(np.mean(cr_egos)) if cr_egos else None,
        "v_eff_mean": v_eff_mean,
        "jerk_rms_mean": jerk_mean,
        "R_int_mean": r_int_mean,
        "J": j_val,
        "per_unit": per_unit,
    }, ref_seeds, valid_by_seed


def select_rho_on_dev(dev_rows, *, spec=None, candidate_rhos=CANDIDATE_RHOS,
                      expected_units=None, enforce_dev_seeds=True,
                      dev_seed_range=(DEV_SEED_MIN, DEV_SEED_MAX),
                      w_v=W_V, w_j=W_J, v_target=V_TARGET, jerk_ref=JERK_REF, tie_tol=TIE_TOL):
    """Select compromise rho*(D) exclusively on dev Mode B rows (protocol 7.8).

    Refuses any table containing test scenario seeds (100 000..199 999) or seeds outside
    `dev_seed_range` when `enforce_dev_seeds=True`, enforces Mode B unit uniqueness across
    `(D, rho)` cells and identical scenario sets within each density `D`, and NEVER appoints
    an inadmissible rho as rho*(D).
    """
    if not dev_rows:
        raise CompromiseSelectionError("empty dev episode table")
    spec = DesignSpec() if spec is None else spec
    n_units = spec.n_units if expected_units is None else expected_units
    cand_rhos = tuple(round(float(r), 6) for r in candidate_rhos)
    if not cand_rhos:
        raise CompromiseSelectionError("candidate_rhos must be non-empty")
    cand_set = set(cand_rhos)
    allowed_densities = tuple(int(d) for d in spec.densities)
    dev_lo, dev_hi = int(dev_seed_range[0]), int(dev_seed_range[1])

    if enforce_dev_seeds:
        for r in dev_rows:
            s = _parse_int_seed(r.get("episode_seed"))
            if TEST_SEED_MIN <= s <= TEST_SEED_MAX:
                raise CompromiseSelectionError(
                    f"select_rho_on_dev received test episode_seed={s}: "
                    "rho selection is strictly forbidden on test (protocol 7.8)"
                )
            if not (dev_lo <= s <= dev_hi):
                raise CompromiseSelectionError(
                    f"select_rho_on_dev received episode_seed={s} outside dev seed range "
                    f"[{dev_lo}; {dev_hi}] (protocol Table 4)"
                )

    grouped = defaultdict(list)
    seen_seeds = set()
    unit_cells = defaultdict(set)
    unit_to_hash = {}
    hash_to_unit = {}
    for r in dev_rows:
        if normalize_mode(r.get("mode")) != "B":
            continue
        D = _parse_int_seed(r.get("D"), "D")
        rho = parse_rho(r.get("rho"))
        if D in allowed_densities and rho in cand_set:
            unit = "" if r.get("unit") is None else str(r.get("unit")).strip()
            if not unit:
                raise CompromiseSelectionError(f"empty unit identifier for Mode B (D={D}, rho={rho})")
            unit_cells[unit].add((D, rho))
            if "model_sha256" in r:
                sha = parse_sha256(r.get("model_sha256"), "model_sha256")
                prev_sha = unit_to_hash.get(unit)
                if prev_sha is not None and prev_sha != sha:
                    raise CompromiseSelectionError(
                        f"Mode B unit {unit!r} changed model_sha256 on dev: {prev_sha} vs {sha}"
                    )
                unit_to_hash[unit] = sha
                prev_u = hash_to_unit.get(sha)
                if prev_u is not None and prev_u != unit:
                    raise CompromiseSelectionError(
                        f"model_sha256 {sha} shared across distinct Mode B units {prev_u!r} and {unit!r} on dev"
                    )
                hash_to_unit[sha] = unit
            grouped[(D, rho)].append(r)
            seen_seeds.add(_parse_int_seed(r.get("episode_seed")))

    for unit, cells in sorted(unit_cells.items()):
        if len(cells) > 1:
            raise CompromiseSelectionError(
                f"Mode B unit {unit!r} is reused across multiple (D, rho) cells on dev: {sorted(cells)}"
            )

    by_density = {}
    for D in allowed_densities:
        candidates = []
        density_seeds = None
        density_valid = {}
        for rho in cand_rhos:
            cell_rows = grouped.get((D, rho), [])
            if not cell_rows:
                raise CompromiseSelectionError(
                    f"missing dev Mode B rows for (D={D}, rho={rho})"
                )
            info, cell_seeds, cell_valid = _summarize_cell(
                cell_rows, expected_units=n_units,
                w_v=w_v, w_j=w_j, v_target=v_target, jerk_ref=jerk_ref,
            )
            if density_seeds is None:
                density_seeds = cell_seeds
            elif cell_seeds != density_seeds:
                raise CompromiseSelectionError(
                    f"dev scenario set for (D={D}, rho={rho}) differs across candidate rho levels"
                )
            for s, cs in cell_valid.items():
                if s in density_valid and density_valid[s] != cs:
                    raise CompromiseSelectionError(
                        f"inconsistent correct_start for (D={D}, episode_seed={s}) across candidate rho levels"
                    )
                density_valid[s] = cs
            info["rho"] = float(rho)
            candidates.append(info)

        admissible = [c for c in candidates if c["admissible"]]
        if not admissible:
            by_density[str(D)] = {
                "D": int(D),
                "status": "no_admissible_candidate",
                "selected_rho": None,
                "selected_J_dev": None,
                "selected_v_eff_dev": None,
                "selected_jerk_rms_dev": None,
                "selected_R_int_dev": None,
                "tie_break_applied": False,
                "tie_group_rhos": [],
                "admissible_rhos": [],
                "note": (
                    f"No candidate rho in {{{', '.join(f'{r:g}' for r in cand_rhos)}}} s achieved H1a "
                    "confirmation across all Mode B policies on dev. No compromise parameter is assigned; "
                    "inadmissible levels are NOT promoted to rho*(D)."
                ),
                "candidates": candidates,
            }
        else:
            j_max = max(c["J"] for c in admissible)
            tie_group = [c for c in admissible if (j_max - c["J"]) < float(tie_tol)]
            tie_break = len(tie_group) > 1
            winner = min(tie_group, key=lambda c: (c["R_int_mean"], -c["J"], -c["rho"]))
            by_density[str(D)] = {
                "D": int(D),
                "status": "selected",
                "selected_rho": float(winner["rho"]),
                "selected_J_dev": float(winner["J"]),
                "selected_v_eff_dev": float(winner["v_eff_mean"]),
                "selected_jerk_rms_dev": float(winner["jerk_rms_mean"]),
                "selected_R_int_dev": float(winner["R_int_mean"]),
                "tie_break_applied": bool(tie_break),
                "tie_group_rhos": [float(c["rho"]) for c in tie_group],
                "admissible_rhos": [float(c["rho"]) for c in admissible],
                "note": (
                    f"Selected via tie-break (smallest R_int among admissible levels within |dJ| < {tie_tol:g})."
                    if tie_break else
                    "Selected as unique J(rho) maximizer among admissible dev candidates."
                ),
                "candidates": candidates,
            }

    return {
        "schema_version": 1,
        "source_split": "dev",
        "reselection_forbidden_on_test": True,
        "criterion": {
            "w_v": float(w_v),
            "w_j": float(w_j),
            "v_target": float(v_target),
            "jerk_ref": float(jerk_ref),
            "tie_tol": float(tie_tol),
            "candidate_rhos": list(cand_rhos),
            "h1a_delta": B.DELTA,
            "h1a_alpha": B.ALPHA,
        },
        "dev_seed_range": [dev_lo, dev_hi],
        "n_dev_scenarios_seen": len(seen_seeds),
        "dev_seed_min": min(seen_seeds) if seen_seeds else None,
        "dev_seed_max": max(seen_seeds) if seen_seeds else None,
        "by_density": by_density,
    }


def evaluate_selected_rho_on_test(test_rows, selection, *, spec=None, expected_units=None,
                                  enforce_test_seeds=True,
                                  dev_seed_range=(DEV_SEED_MIN, DEV_SEED_MAX)):
    """Out-of-sample test evaluation of the compromise rho*(D) frozen on dev (protocol 7.8).

    Strictly NEVER re-selects rho on test. Refuses dev-split rows masquerading as test rows,
    rejects tampered or contradictory `selected_rho.json` artifacts (illegal candidate rho,
    inadmissible rho marked selected, non-null rho with `no_admissible_candidate`), and keeps
    densities with `status = "no_admissible_candidate"` unselected on test.
    """
    if not isinstance(selection, dict) or selection.get("source_split") != "dev":
        raise CompromiseSelectionError(
            "test compromise evaluation requires a frozen selection artifact with source_split='dev'"
        )
    if selection.get("reselection_forbidden_on_test") is not True:
        raise CompromiseSelectionError(
            "frozen selection artifact must explicitly set reselection_forbidden_on_test=True"
        )
    by_density = selection.get("by_density")
    if not isinstance(by_density, dict) or not by_density:
        raise CompromiseSelectionError("frozen selection artifact has missing or empty 'by_density'")
    if not test_rows:
        raise CompromiseSelectionError("empty test episode table")

    crit = selection.get("criterion") or {}
    w_v = float(crit.get("w_v", W_V))
    w_j = float(crit.get("w_j", W_J))
    v_target = float(crit.get("v_target", V_TARGET))
    jerk_ref = float(crit.get("jerk_ref", JERK_REF))
    cand_rhos = tuple(round(float(r), 6) for r in crit.get("candidate_rhos", CANDIDATE_RHOS))
    cand_set = set(cand_rhos)

    if spec is not None:
        missing_ds = [int(d) for d in spec.densities if str(int(d)) not in by_density]
        if missing_ds:
            raise CompromiseSelectionError(
                f"frozen selection artifact missing required densities from design: {missing_ds}"
            )

    if enforce_test_seeds:
        forbidden_ranges = [(int(dev_seed_range[0]), int(dev_seed_range[1]))]
        sel_range = selection.get("dev_seed_range")
        if isinstance(sel_range, (list, tuple)) and len(sel_range) == 2:
            forbidden_ranges.append((int(sel_range[0]), int(sel_range[1])))
        dmin = selection.get("dev_seed_min")
        dmax = selection.get("dev_seed_max")
        if dmin is not None and dmax is not None:
            forbidden_ranges.append((int(dmin), int(dmax)))
        for r in test_rows:
            if normalize_mode(r.get("mode")) != "B":
                continue
            s = _parse_int_seed(r.get("episode_seed"))
            for lo, hi in forbidden_ranges:
                if lo <= s <= hi:
                    raise CompromiseSelectionError(
                        f"evaluate_selected_rho_on_test received dev episode_seed={s} "
                        f"(in dev range [{lo}; {hi}]): test compromise evaluation must run strictly on test"
                    )

    by_density_out = {}
    for d_key, entry in sorted(by_density.items(), key=lambda kv: int(kv[0])):
        D = int(d_key)
        dev_status = entry.get("status")
        rho_star = entry.get("selected_rho")
        if dev_status not in VALID_DEV_STATUSES:
            raise CompromiseSelectionError(
                f"D={D}: invalid dev status {dev_status!r}, expected one of {VALID_DEV_STATUSES}"
            )
        if dev_status == "no_admissible_candidate":
            if rho_star is not None:
                raise CompromiseSelectionError(
                    f"D={D}: contradictory selection artifact has status='no_admissible_candidate' "
                    f"but non-null selected_rho={rho_star!r} (inadmissible fallback is forbidden)"
                )
            by_density_out[str(D)] = {
                "D": D,
                "dev_status": dev_status,
                "selected_rho": None,
                "evaluated": False,
                "reselected_on_test": False,
                "J_dev": None,
                "J_test": None,
                "delta_J": None,
                "note": (
                    "No admissible candidate on dev; rho*(D) was not selected and is NOT "
                    "re-selected or substituted on test."
                ),
            }
            continue

        if rho_star is None:
            raise CompromiseSelectionError(
                f"D={D}: contradictory selection artifact has status='selected' but selected_rho=None"
            )
        target_rho = parse_rho(rho_star)
        if target_rho not in cand_set:
            raise CompromiseSelectionError(
                f"D={D}: selected_rho={target_rho} is outside allowed candidate_rhos {sorted(cand_set)}"
            )
        if isinstance(entry.get("candidates"), list) and entry["candidates"]:
            matching_cands = [
                c for c in entry["candidates"] if parse_rho(c.get("rho")) == target_rho
            ]
            if not matching_cands or matching_cands[0].get("admissible") is not True:
                raise CompromiseSelectionError(
                    f"D={D}: selected_rho={target_rho} is not admissible in dev candidates "
                    "(promoting an inadmissible candidate is forbidden)"
                )

        matched = [
            r for r in test_rows
            if normalize_mode(r.get("mode")) == "B"
            and _parse_int_seed(r.get("D"), "D") == D
            and parse_rho(r.get("rho")) == target_rho
        ]
        if not matched:
            raise CompromiseSelectionError(
                f"no test Mode B rows found for dev-selected (D={D}, rho*={target_rho})"
            )
        cell, _, _ = _summarize_cell(
            matched, expected_units=expected_units,
            w_v=w_v, w_j=w_j, v_target=v_target, jerk_ref=jerk_ref,
        )
        j_dev = _parse_finite_float(entry, "selected_J_dev")
        v_eff_dev = _parse_finite_float(entry, "selected_v_eff_dev")
        jerk_dev = _parse_finite_float(entry, "selected_jerk_rms_dev")
        r_int_dev = _parse_finite_float(entry, "selected_R_int_dev")
        j_test = float(cell["J"])
        by_density_out[str(D)] = {
            "D": D,
            "dev_status": dev_status,
            "selected_rho": float(target_rho),
            "evaluated": True,
            "reselected_on_test": False,
            "J_dev": j_dev,
            "J_test": j_test,
            "delta_J": float(j_test - j_dev),
            "v_eff_dev": v_eff_dev,
            "v_eff_test": float(cell["v_eff_mean"]),
            "jerk_rms_dev": jerk_dev,
            "jerk_rms_test": float(cell["jerk_rms_mean"]),
            "R_int_dev": r_int_dev,
            "R_int_test": float(cell["R_int_mean"]),
            "CR_total_test": float(cell["CR_total_mean"]),
            "CR_ego_op_test": cell["CR_ego_op_mean"],
            "n_units_test": cell["n_units"],
            "h1a_confirmed_on_test": cell["n_confirmed"],
            "h1a_all_confirmed_on_test": bool(cell["admissible"]),
            "max_cp_upper_95_test": cell["max_cp_upper_95"],
            "per_unit_test": cell["per_unit"],
            "note": (
                "Out-of-sample test evaluation of dev-frozen rho*(D); rho was NOT re-selected on test "
                "and this evaluation is separate from confirmatory H1-H3 tests."
            ),
        }

    return {
        "schema_version": 1,
        "role": "out_of_sample_compromise_evaluation_separate_from_H1_H3",
        "source_split": "dev",
        "evaluated_split": "test",
        "reselected_on_test": False,
        "criterion": dict(crit),
        "by_density": by_density_out,
    }


def format_selection_markdown(selection):
    crit = selection.get("criterion") or {}
    w_v = float(crit.get("w_v", W_V))
    w_j = float(crit.get("w_j", W_J))
    v_target = float(crit.get("v_target", V_TARGET))
    jerk_ref = float(crit.get("jerk_ref", JERK_REF))
    tie_tol = float(crit.get("tie_tol", TIE_TOL))
    cand_rhos = crit.get("candidate_rhos", CANDIDATE_RHOS)
    cand_str = ", ".join(f"{float(r):g}" for r in cand_rhos)
    lines = [
        "# Dev Compromise Selection of rho*(D) (protocol 7.8)",
        "",
        f"Selection performed strictly on dev (Mode B, rho in {{{cand_str}}} s). "
        "Test is NOT used in selection and rho is NOT re-selected on test.",
        "",
        f"Criterion: `J(rho) = {w_v:g} * (v_eff / {v_target:g}) - {w_j:g} * (JerkRMS / {jerk_ref:g})`, "
        f"tie-break `|dJ| < {tie_tol:g}` -> smaller `R_int`.",
        "",
        "| D | status | selected rho* | J_dev | v_eff_dev | JerkRMS_dev | R_int_dev | admissible rhos | tie-break |",
        "|---:|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for d_key, e in sorted(selection["by_density"].items(), key=lambda kv: int(kv[0])):
        def _f(v):
            return "—" if v is None else f"{v:.4f}"
        rho_str = "—" if e["selected_rho"] is None else f"{e['selected_rho']:g}"
        lines.append(
            f"| {d_key} | {e['status']} | {rho_str} | "
            f"{_f(e['selected_J_dev'])} | {_f(e['selected_v_eff_dev'])} | "
            f"{_f(e['selected_jerk_rms_dev'])} | {_f(e['selected_R_int_dev'])} | "
            f"{', '.join(f'{r:g}' for r in e['admissible_rhos']) or 'none'} | "
            f"{'yes' if e['tie_break_applied'] else 'no'} |"
        )
    lines.append("")
    lines.append("## Per-candidate dev breakdown")
    lines.append("")
    lines.append("| D | rho | admissible | H1a confirmed | max CP upper 95% | v_eff | JerkRMS | R_int | J |")
    lines.append("|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for d_key, e in sorted(selection["by_density"].items(), key=lambda kv: int(kv[0])):
        for c in e["candidates"]:
            up = "—" if c["max_cp_upper_95"] is None else f"{c['max_cp_upper_95']:.4f}"
            lines.append(
                f"| {d_key} | {c['rho']:g} | {'yes' if c['admissible'] else 'no'} | "
                f"{c['n_confirmed']}/{c['n_units']} | {up} | {c['v_eff_mean']:.4f} | "
                f"{c['jerk_rms_mean']:.4f} | {c['R_int_mean']:.4f} | {c['J']:.4f} |"
            )
    return "\n".join(lines) + "\n"
