"""Tests for instructor follow-up remarks 2, 3, 4:
  * Remark 2: DesignSpec.from_config / power.specs_from_config sync and conservative 95% CP
    valid-start projection from the full 1500-seed dev start-state audit;
  * Remark 3: strict unit <-> model_sha256 bijection in validate_policy_identity, full manifest
    validation (Mode A single-checkpoint reuse across rho, Mode B distinct checkpoint per
    (D, rho, seed), exact last-checkpoint rule, on-disk SHA-256 verification);
  * Remark 4: dev-only compromise rho*(D) selection (protocol 7.8), no inadmissible fallback,
    refusal of test seeds in selection, frozen out-of-sample test evaluation without re-selection,
    and explicit Part I / Part II separation in analysis.run.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from analysis import compromise as C
from analysis import power as W
from analysis import run as R
from analysis.design import (DesignCompletenessError, DesignSpec, EXPECTED_CHECKPOINT_RULE,
                             parse_sha256, validate_design_completeness, validate_model_manifest,
                             validate_policy_identity)

REPO = Path(__file__).resolve().parents[2]
MAIN_CFG = REPO / "configs" / "main_series.json"
DEV_STARTS_CSV = REPO / "runs" / "dev_start_audit" / "dev_start_states.csv"

SMALL = DesignSpec(
    densities=(10, 25),
    h1a_rhos=(0.6, 1.0),
    h23_rhos=(0.4, 0.6, 1.0),
    descriptive_rhos=(0.1, 0.2),
    n_units=2,
    common_scenarios=frozenset({100_000, 100_001, 100_002}),
    b2_scenarios=frozenset({100_000, 100_001, 100_002, 100_003}),
)


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_manifest_and_rows(spec=SMALL, *, tmp_path=None, extra_rhos=(), include_metrics=True):
    """Build a consistent manifest + episode table (optionally with real files on disk)."""
    models = []
    rows = []
    rhos = list(spec.h23_rhos) + list(extra_rhos)
    rng = np.random.default_rng(17)
    idx = 0

    def _register(arm, unit, model_id, D, rho_train, us):
        nonlocal idx
        rel = f"models/{model_id.replace(':', '_')}/final_model.npz"
        if tmp_path is not None:
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(f"weights:{model_id}:{idx}".encode("utf-8"))
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            sha = _sha(f"file:{model_id}:{idx}")
        wsha = _sha(f"qweights:{model_id}:{idx}")
        rec = {
            "run_index": idx,
            "run_id": model_id.replace(":", "_"),
            "arm": arm,
            "unit": unit,
            "model_id": model_id,
            "D": D,
            "rho_train": rho_train,
            "unit_seed": us,
            "train_seed_start": 1_000_000 + idx * 100_000,
            "budget_steps": 100_000,
            "actual_steps": 100_000,
            "actual_updates": 99_001,
            "episodes": 500,
            "checkpoint_rule": EXPECTED_CHECKPOINT_RULE,
            "checkpoint_path": rel,
            "model_sha256": sha,
            "weights_sha256": wsha,
            "git_commit": "0" * 40,
        }
        models.append(rec)
        idx += 1
        return rec

    for D in spec.densities:
        # Mode A: ONE B1 checkpoint per (D, us) reused across ALL rhos
        for us in range(spec.n_units):
            rec_a = _register("B1", f"A:{D}:{us}", f"B1:{D}:{us}", D, None, us)
            for rho in rhos:
                for s in sorted(spec.common_scenarios):
                    r = dict(
                        mode="A", D=D, rho=rho, unit=rec_a["unit"], unit_seed=us,
                        episode_seed=s, model_id=rec_a["model_id"],
                        checkpoint_path=rec_a["checkpoint_path"],
                        model_sha256=rec_a["model_sha256"],
                        weights_sha256=rec_a["weights_sha256"],
                        correct_start=1, rho_cls=rho, crashed=0, crash_category="", h1_event=0,
                    )
                    if include_metrics:
                        r.update(E=180, N_att=10, N_blocked=5, N_exec=2,
                                 v_eff=float(18.0 - 0.1 * D - 3.0 * rho + rng.normal(0, 0.2)),
                                 jerk_rms=float(4.0 + 0.5 * rho), R_int=float(0.1 + 0.05 * rho))
                    rows.append(r)

        # Mode B: SEPARATE checkpoint per (D, rho, us)
        for rho in rhos:
            for us in range(spec.n_units):
                rec_b = _register("B", f"B:{D}:{rho}:{us}", f"B:{D}:{rho}:{us}", D, rho, us)
                for s in sorted(spec.common_scenarios):
                    r = dict(
                        mode="B", D=D, rho=rho, unit=rec_b["unit"], unit_seed=us,
                        episode_seed=s, model_id=rec_b["model_id"],
                        checkpoint_path=rec_b["checkpoint_path"],
                        model_sha256=rec_b["model_sha256"],
                        weights_sha256=rec_b["weights_sha256"],
                        correct_start=1, rho_cls=rho, crashed=0, crash_category="", h1_event=0,
                    )
                    if include_metrics:
                        r.update(E=180, N_att=10, N_blocked=2, N_exec=2,
                                 v_eff=float(19.0 - 0.1 * D - 3.5 * rho + rng.normal(0, 0.2)),
                                 jerk_rms=float(3.0 + 0.4 * rho), R_int=float(0.05 + 0.04 * rho))
                    rows.append(r)

        # Baseline 2: dedicated per (D, us)
        for us in range(spec.n_units):
            rec_b2 = _register("B2", f"B2:{D}:{us}", f"B2:{D}:{us}", D, None, us)
            for s in sorted(spec.b2_scenarios):
                ev = int(s % 2 == 0)
                r = dict(
                    mode="B2", D=D, rho="", unit=rec_b2["unit"], unit_seed=us,
                    episode_seed=s, model_id=rec_b2["model_id"],
                    checkpoint_path=rec_b2["checkpoint_path"],
                    model_sha256=rec_b2["model_sha256"],
                    weights_sha256=rec_b2["weights_sha256"],
                    correct_start=1, rho_cls=1.0, crashed=1,
                    crash_category="CR_ego_op (reaction)" if ev else "CR_env_op (rear-end)",
                    h1_event=ev,
                )
                if include_metrics:
                    r.update(E=120, N_att=12, N_blocked=0, N_exec=3,
                             v_eff=10.0, jerk_rms=8.0, R_int=0.0)
                rows.append(r)

    manifest = {
        "schema_version": 1,
        "checkpoint_rule": EXPECTED_CHECKPOINT_RULE,
        "config_sha256": _sha("config"),
        "budget_steps": 100_000,
        "total_expected_runs": len(models),
        "total_completed_runs": len(models),
        "git": {"commit": "a" * 40, "dirty": False},
        "models": models,
    }
    return manifest, rows


# ---------------------------------------------------------------------- Remark 2: config & dev power
def test_design_spec_and_power_sync_with_main_series_config():
    spec = DesignSpec.from_config(MAIN_CFG)
    assert spec == DesignSpec()
    assert len(spec.common_scenarios) == 1000
    assert len(spec.b2_scenarios) == 1500
    assert spec.common_scenarios.issubset(spec.b2_scenarios)

    h1a, h1b = W.specs_from_config(MAIN_CFG)
    assert h1a["n_nominal"] == 1000 and h1a["checks_per_D"] == 20
    assert h1b["n_nominal"] == 1500 and h1b["checks_per_D"] == 5


def test_design_spec_from_config_rejects_non_subset_scenarios(tmp_path):
    cfg = json.loads(MAIN_CFG.read_text(encoding="utf-8"))
    cfg["scenario_sets"]["test"]["b2_start"] = 200_000
    p = tmp_path / "bad_cfg.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(DesignCompletenessError, match="subset"):
        DesignSpec.from_config(p)


def test_real_dev_start_audit_power_meets_target_at_point_and_conservative_95_lower_bound():
    counts = W.read_start_counts(DEV_STARTS_CSV)
    assert counts == {10: (500, 500), 25: (500, 500), 40: (500, 500)}
    h1a, h1b = W.specs_from_config(MAIN_CFG)
    cons = W.conservative_start_projection(counts, h1a, h1b)
    assert cons["expansion_needed"] is False
    assert cons["required_assigned_h1a"] == 1000
    assert cons["required_assigned_h1b"] == 1500
    assert cons["h1a"]["bound"] >= W.TARGET
    assert cons["h1b"]["bound"] >= W.TARGET
    assert cons["h1a"]["n_valid"] == {10: 994, 25: 994, 40: 994}
    assert cons["h1b"]["n_valid"] == {10: 1491, 25: 1491, 40: 1491}


def test_conservative_projection_detects_when_pre_test_expansion_is_required():
    # Degraded valid-start rate at D=40 (450/500 = 90%) drops H1b Boole bound below 0.80
    degraded = {10: (500, 500), 25: (500, 500), 40: (500, 450)}
    cons = W.conservative_start_projection(degraded, W.H1A, W.H1B)
    assert cons["expansion_needed"] is True
    assert cons["h1b"]["bound"] < W.TARGET
    assert cons["required_assigned_h1b"] > 1500
    # Verifying the recommended enlarged assigned count actually achieves target >= 0.80
    enlarged = dict(W.H1B, n_nominal=cons["required_assigned_h1b"])
    n_enlarged = {D: int(np.floor(enlarged["n_nominal"] * cons["p_low"][D])) for D in W.DENSITIES}
    assert W.hypothesis_power(W.PowerInput(enlarged, n_enlarged))["bound"] >= W.TARGET


# ---------------------------------------------------------------------- Remark 3: hashes & manifest
def test_parse_sha256_strict():
    good = "A" * 64
    assert parse_sha256(good) == "a" * 64
    for bad in ("", "abc", "g" * 64, "a" * 63, "a" * 65, None, 12345):
        with pytest.raises(DesignCompletenessError):
            parse_sha256(bad)


def test_model_sha256_and_manifest_validation_passes_on_clean_bundle(tmp_path):
    manifest, rows = _make_manifest_and_rows(SMALL, tmp_path=tmp_path, extra_rhos=(0.1, 0.2))
    assert validate_design_completeness(rows, SMALL) is None
    res = validate_model_manifest(rows, manifest, SMALL, run_root=tmp_path, verify_files=True)
    assert res["verified"] is True
    # 2 D x 2 seeds = 4 Mode A hashes (reused across all 5 rho!)
    assert res["mode_a_unique_hashes"] == 4
    # 2 D x 5 rhos x 2 seeds = 20 distinct Mode B hashes
    assert res["mode_b_unique_hashes"] == 20
    # 2 D x 2 seeds = 4 Baseline 2 hashes
    assert res["b2_unique_hashes"] == 4
    assert res["files_verified"] == 28


def test_adversarial_hash_attacks_are_rejected():
    # Attack 1: Mode A keeps identical unit name across rho, but swaps weights at rho=0.6
    _, rows1 = _make_manifest_and_rows(SMALL)
    for r in rows1:
        if r["mode"] == "A" and r["D"] == 10 and r["unit_seed"] == 0 and r["rho"] == 0.6:
            r["model_sha256"] = _sha("rogue_mode_a_weights")
    with pytest.raises(DesignCompletenessError, match="changed model_sha256"):
        validate_policy_identity(rows1, SMALL)

    # Attack 2: Mode B gives distinct unit names for rho=0.4 and rho=0.6, but reuses the same weights!
    _, rows2 = _make_manifest_and_rows(SMALL)
    sha_04 = next(r["model_sha256"] for r in rows2 if r["unit"] == "B:10:0.4:0")
    for r in rows2:
        if r["unit"] == "B:10:0.6:0":
            r["model_sha256"] = sha_04
    with pytest.raises(DesignCompletenessError, match="shared across distinct units"):
        validate_policy_identity(rows2, SMALL)

    # Attack 3: Mode B secretly reuses a Mode A (Baseline 1) checkpoint hash
    _, rows3 = _make_manifest_and_rows(SMALL)
    sha_a = next(r["model_sha256"] for r in rows3 if r["unit"] == "A:10:0")
    for r in rows3:
        if r["unit"] == "B:10:0.4:0":
            r["model_sha256"] = sha_a
    with pytest.raises(DesignCompletenessError, match="shared across distinct units"):
        validate_policy_identity(rows3, SMALL)

    # Attack 4: missing model_sha256 when required
    _, rows4 = _make_manifest_and_rows(SMALL)
    for r in rows4:
        del r["model_sha256"]
    with pytest.raises(DesignCompletenessError, match="missing required model_sha256"):
        validate_policy_identity(rows4, SMALL, require_model_hash=True)


def test_manifest_rejects_tampered_file_wrong_checkpoint_rule_wrong_rho_and_step_mismatch(tmp_path):
    manifest, rows = _make_manifest_and_rows(SMALL, tmp_path=tmp_path)

    # Tamper a Mode A checkpoint file on disk -> verify_files catches it
    ckpt_a = tmp_path / manifest["models"][0]["checkpoint_path"]
    ckpt_a.write_bytes(b"TAMPERED_BYTES")
    with pytest.raises(DesignCompletenessError, match="on-disk SHA-256 mismatch"):
        validate_model_manifest(rows, manifest, SMALL, run_root=tmp_path, verify_files=True)

    # Wrong checkpoint_rule (e.g. best validation selection instead of last checkpoint)
    m_rule, r_rule = _make_manifest_and_rows(SMALL)
    m_rule["checkpoint_rule"] = "best_validation_checkpoint"
    with pytest.raises(DesignCompletenessError, match="checkpoint_rule"):
        validate_model_manifest(r_rule, m_rule, SMALL)

    # actual_steps != budget_steps
    m_steps, r_steps = _make_manifest_and_rows(SMALL)
    m_steps["models"][0]["actual_steps"] = 95_000
    with pytest.raises(DesignCompletenessError, match="actual_steps"):
        validate_model_manifest(r_steps, m_steps, SMALL)

    # Mode B row bound to a Mode B checkpoint trained at a different rho
    m_rho, r_rho = _make_manifest_and_rows(SMALL)
    rec_b06 = next(m for m in m_rho["models"] if m["unit"] == "B:10:0.6:0")
    rec_b06["rho_train"] = 0.4
    with pytest.raises(DesignCompletenessError, match="exact rho"):
        validate_model_manifest(r_rho, m_rho, SMALL)

    # Mode A bound to an arm='B' checkpoint instead of frozen Baseline 1 (arm='B1')
    m_arm, r_arm = _make_manifest_and_rows(SMALL)
    rec_a = next(m for m in m_arm["models"] if m["unit"] == "A:10:0")
    rec_a["arm"] = "B"
    rec_a["rho_train"] = 0.6
    with pytest.raises(DesignCompletenessError, match="frozen Baseline 1"):
        validate_model_manifest(r_arm, m_arm, SMALL)


# ---------------------------------------------------------------------- Remark 4: dev selection & test transfer
def _dev_rows_for_compromise(D_configs, *, n_ep=500, n_units=5, seed_base=20_000):
    """Build synthetic dev Mode B episode rows with exact per-(D, rho) events/metrics."""
    rows = []
    for D, rho_specs in D_configs.items():
        for rho, cfg in rho_specs.items():
            events_per_unit = cfg["events"]          # list of len n_units
            v_eff = cfg["v_eff"]
            jerk = cfg["jerk_rms"]
            r_int = cfg["R_int"]
            for u in range(n_units):
                n_ev = events_per_unit[u]
                for i in range(n_ep):
                    ev = 1 if i < n_ev else 0
                    rows.append({
                        "mode": "B",
                        "D": D,
                        "rho": rho,
                        "unit": f"B:{D}:{rho}:{u}",
                        "unit_seed": u,
                        "episode_seed": seed_base + i,
                        "correct_start": 1,
                        "crashed": ev,
                        "h1_event": ev,
                        "v_eff": v_eff,
                        "jerk_rms": jerk,
                        "R_int": r_int,
                    })
    return rows


def test_compromise_selection_on_dev_formula_admissibility_tie_break_and_empty_set():
    # D=10: rho=0.4 has 1 unit with 9/500 events (unconfirmed: threshold is <= 8!) -> INADMISSIBLE;
    #       rho=0.6 (J higher by > 0.01) and rho=1.0 both admissible -> picks 0.6.
    # D=25: rho=0.6 and rho=1.0 both admissible with |dJ| < 0.01 -> tie-break picks smaller R_int (0.6).
    # D=40: NONE admissible (all have >= 1 unit with >= 9 events) -> status='no_admissible_candidate',
    #       selected_rho=None (NEVER appoints an inadmissible fallback!).
    # Extra rho=0.2 at D=10 with 0 events and v_eff=30 must be completely ignored.
    dev_rows = _dev_rows_for_compromise({
        10: {
            0.2: dict(events=[0, 0, 0, 0, 0], v_eff=30.0, jerk_rms=0.0, R_int=0.0),
            0.4: dict(events=[2, 2, 2, 2, 9], v_eff=28.0, jerk_rms=1.0, R_int=0.02),
            0.6: dict(events=[2, 3, 2, 1, 2], v_eff=24.0, jerk_rms=2.0, R_int=0.10),
            1.0: dict(events=[1, 1, 1, 1, 1], v_eff=21.0, jerk_rms=2.0, R_int=0.20),
        },
        25: {
            0.4: dict(events=[10, 10, 10, 10, 10], v_eff=20.0, jerk_rms=2.0, R_int=0.05),
            0.6: dict(events=[1, 2, 1, 2, 1], v_eff=18.0, jerk_rms=3.0, R_int=0.08),
            1.0: dict(events=[1, 1, 1, 1, 1], v_eff=18.2, jerk_rms=3.0, R_int=0.25),
        },
        40: {
            0.4: dict(events=[12, 12, 12, 12, 12], v_eff=12.0, jerk_rms=4.0, R_int=0.10),
            0.6: dict(events=[9, 0, 0, 0, 0], v_eff=11.0, jerk_rms=4.0, R_int=0.20),
            1.0: dict(events=[9, 1, 1, 1, 1], v_eff=10.0, jerk_rms=3.0, R_int=0.30),
        },
    })
    sel = C.select_rho_on_dev(dev_rows)
    assert sel["source_split"] == "dev" and sel["reselection_forbidden_on_test"] is True

    d10 = sel["by_density"]["10"]
    assert d10["status"] == "selected" and d10["selected_rho"] == 0.6
    assert d10["admissible_rhos"] == [0.6, 1.0] and d10["tie_break_applied"] is False
    assert d10["selected_J_dev"] == pytest.approx(C.compute_j(24.0, 2.0))

    d25 = sel["by_density"]["25"]
    # J(1.0) - J(0.6) = 0.7 * 0.2 / 30 = 0.00467 < 0.01 -> tie-break picks smaller R_int (0.6)
    assert d25["status"] == "selected" and d25["selected_rho"] == 0.6
    assert d25["tie_break_applied"] is True and d25["tie_group_rhos"] == [0.6, 1.0]

    d40 = sel["by_density"]["40"]
    assert d40["status"] == "no_admissible_candidate"
    assert d40["selected_rho"] is None and d40["selected_J_dev"] is None
    assert d40["admissible_rhos"] == []

    # Out-of-sample test evaluation: even if test has higher J at rho=1.0 for D=10 and all-zero
    # crashes at D=40, test NEVER re-selects rho!
    test_rows = _dev_rows_for_compromise({
        10: {
            0.4: dict(events=[0] * 5, v_eff=29.0, jerk_rms=0.5, R_int=0.01),
            0.6: dict(events=[1] * 5, v_eff=23.0, jerk_rms=2.5, R_int=0.12),
            1.0: dict(events=[0] * 5, v_eff=27.0, jerk_rms=1.0, R_int=0.15),
        },
        25: {
            0.4: dict(events=[0] * 5, v_eff=22.0, jerk_rms=1.0, R_int=0.05),
            0.6: dict(events=[2] * 5, v_eff=17.5, jerk_rms=3.2, R_int=0.09),
            1.0: dict(events=[0] * 5, v_eff=21.0, jerk_rms=1.0, R_int=0.20),
        },
        40: {
            0.4: dict(events=[0] * 5, v_eff=14.0, jerk_rms=2.0, R_int=0.05),
            0.6: dict(events=[0] * 5, v_eff=13.0, jerk_rms=2.0, R_int=0.10),
            1.0: dict(events=[0] * 5, v_eff=12.0, jerk_rms=2.0, R_int=0.15),
        },
    }, n_ep=50, seed_base=100_000)

    ev = C.evaluate_selected_rho_on_test(test_rows, sel, expected_units=5)
    assert ev["reselected_on_test"] is False
    # D=10 evaluates ONLY frozen rho=0.6 (NOT test-best 0.4 or 1.0)
    assert ev["by_density"]["10"]["evaluated"] is True
    assert ev["by_density"]["10"]["selected_rho"] == 0.6
    assert ev["by_density"]["10"]["J_test"] == pytest.approx(C.compute_j(23.0, 2.5))
    assert ev["by_density"]["10"]["delta_J"] == pytest.approx(
        C.compute_j(23.0, 2.5) - C.compute_j(24.0, 2.0)
    )
    # D=40 stays NOT evaluated even though test had 0 crashes (no re-selection on test!)
    assert ev["by_density"]["40"]["evaluated"] is False
    assert ev["by_density"]["40"]["selected_rho"] is None
    assert ev["by_density"]["40"]["J_test"] is None


def test_compromise_forbids_test_seeds_in_selection_and_rejects_non_dev_artifact():
    bad_dev = _dev_rows_for_compromise(
        {10: {0.4: dict(events=[0] * 5, v_eff=20.0, jerk_rms=2.0, R_int=0.1),
              0.6: dict(events=[0] * 5, v_eff=20.0, jerk_rms=2.0, R_int=0.1),
              1.0: dict(events=[0] * 5, v_eff=20.0, jerk_rms=2.0, R_int=0.1)}},
        n_ep=10, seed_base=100_000,
    )
    with pytest.raises(C.CompromiseSelectionError, match="forbidden on test"):
        C.select_rho_on_dev(bad_dev, spec=DesignSpec(densities=(10,)))

    with pytest.raises(C.CompromiseSelectionError, match="source_split='dev'"):
        C.evaluate_selected_rho_on_test(bad_dev, {"source_split": "test", "by_density": {}})


def test_analysis_run_cli_verifies_manifest_and_separates_part_i_and_part_ii(tmp_path):
    spec3 = DesignSpec(
        densities=(10, 25, 40),
        h1a_rhos=(0.6, 1.0),
        h23_rhos=(0.4, 0.6, 1.0),
        descriptive_rhos=(0.1, 0.2),
        n_units=2,
        common_scenarios=frozenset({100_000, 100_001, 100_002}),
        b2_scenarios=frozenset({100_000, 100_001, 100_002, 100_003}),
    )
    manifest, rows = _make_manifest_and_rows(spec3, tmp_path=tmp_path)
    ep_csv = tmp_path / "episodes.csv"
    with open(ep_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Frozen dev selection: D=10 selected rho=0.6, D=25 selected rho=1.0, D=40 no_admissible_candidate
    sel = {
        "schema_version": 1,
        "source_split": "dev",
        "reselection_forbidden_on_test": True,
        "criterion": {"w_v": 0.7, "w_j": 0.3, "v_target": 30.0, "jerk_ref": 10.0, "tie_tol": 0.01},
        "by_density": {
            "10": {"D": 10, "status": "selected", "selected_rho": 0.6,
                   "selected_J_dev": 0.25, "selected_v_eff_dev": 16.0,
                   "selected_jerk_rms_dev": 3.5, "selected_R_int_dev": 0.07},
            "25": {"D": 25, "status": "selected", "selected_rho": 1.0,
                   "selected_J_dev": 0.18, "selected_v_eff_dev": 13.0,
                   "selected_jerk_rms_dev": 3.4, "selected_R_int_dev": 0.09},
            "40": {"D": 40, "status": "no_admissible_candidate", "selected_rho": None,
                   "selected_J_dev": None},
        },
    }
    sel_path = tmp_path / "selected_rho.json"
    sel_path.write_text(json.dumps(sel), encoding="utf-8")

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    rc = R.main([
        "--episodes", str(ep_csv), "--out", str(out_dir),
        "--manifest", str(m_path), "--run-root", str(tmp_path), "--verify-checkpoints",
        "--selected-rho", str(sel_path),
        "--design", "pilot", "--boot", "9", "--boot-sens", "19", "--boot-diff", "50",
    ])
    assert rc == 0
    md = (out_dir / "analysis.md").read_text(encoding="utf-8")
    js = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    assert "## Part I. Confirmatory hypothesis checks" in md
    assert "## Part II. Out-of-sample evaluation of dev-selected compromise" in md
    assert "Model manifest verified" in md
    assert "no_admissible_candidate" in md
    assert js["manifest_verification"]["verified"] is True
    assert js["manifest_verification"]["files_verified"] == 30
    assert js["compromise_evaluation"]["by_density"]["10"]["evaluated"] is True
    assert js["compromise_evaluation"]["by_density"]["10"]["selected_rho"] == 0.6
    assert js["compromise_evaluation"]["by_density"]["25"]["evaluated"] is True
    assert js["compromise_evaluation"]["by_density"]["25"]["selected_rho"] == 1.0
    assert js["compromise_evaluation"]["by_density"]["40"]["evaluated"] is False
    assert js["compromise_evaluation"]["by_density"]["40"]["selected_rho"] is None

    # Tamper a file -> CLI exits with code 2
    ckpt = tmp_path / manifest["models"][0]["checkpoint_path"]
    ckpt.write_bytes(b"CORRUPTED")
    rc_bad = R.main([
        "--episodes", str(ep_csv), "--out", str(out_dir),
        "--manifest", str(m_path), "--run-root", str(tmp_path), "--verify-checkpoints",
        "--design", "pilot", "--boot", "5", "--boot-sens", "5", "--boot-diff", "10",
    ])
    assert rc_bad == 2


def test_post_hoc_extra_episode_rejected_in_primary_and_descriptive_cells():
    _, rows = _make_manifest_and_rows(SMALL, extra_rhos=(0.2,))
    assert validate_design_completeness(rows, SMALL) is None

    # Adding an extra post-hoc test episode to Mode B primary cell fails completeness
    extra_primary = dict(next(r for r in rows if r["mode"] == "B" and r["rho"] == 0.6))
    extra_primary["episode_seed"] = 109_999
    with pytest.raises(DesignCompletenessError, match="scenario set differs"):
        validate_design_completeness(rows + [extra_primary], SMALL)

    # Adding an extra post-hoc test episode to a descriptive rho=0.2 cell also fails
    extra_desc = dict(next(r for r in rows if r["mode"] == "B" and r["rho"] == 0.2))
    extra_desc["episode_seed"] = 109_999
    with pytest.raises(DesignCompletenessError, match="post-hoc episode_seed"):
        validate_design_completeness(rows + [extra_desc], SMALL)


def test_compromise_rejects_duplicate_episode_seeds():
    rows = _dev_rows_for_compromise(
        {10: {0.4: dict(events=[0] * 2, v_eff=20.0, jerk_rms=2.0, R_int=0.1),
              0.6: dict(events=[0] * 2, v_eff=20.0, jerk_rms=2.0, R_int=0.1),
              1.0: dict(events=[0] * 2, v_eff=20.0, jerk_rms=2.0, R_int=0.1)}},
        n_ep=3, n_units=2, seed_base=20_000,
    )
    rows.append(dict(rows[0]))
    with pytest.raises(C.CompromiseSelectionError, match="duplicate episode_seed"):
        C.select_rho_on_dev(rows, spec=DesignSpec(densities=(10,), n_units=2))


# ---------------------------------------------------------------------- Review hardening regressions
def test_power_required_assigned_count_avoids_discrete_sawtooth_drops():
    """For every degraded valid-start rate, required_assigned_count must guarantee Boole joint
    power >= 0.80 uniformly across ALL realized n_valid in [floor(N * p_low[D]), N]."""
    for counts in (
        {10: (500, 500), 25: (500, 500), 40: (500, 450)},
        {10: (500, 490), 25: (500, 490), 40: (500, 490)},
        {10: (500, 485), 25: (500, 485), 40: (500, 485)},
    ):
        cons = W.conservative_start_projection(counts, W.H1A, W.H1B)
        req_a = cons["required_assigned_h1a"]
        req_b = cons["required_assigned_h1b"]
        assert req_b >= req_a
        min_a, _ = W.interval_min_power(W.H1A, cons["p_low"], req_a)
        min_b, _ = W.interval_min_power(W.H1B, cons["p_low"], req_b)
        assert min_a >= W.TARGET
        assert min_b >= W.TARGET
        # Spot-check every integer n_valid in [floor(req_b * p_low[40]), req_b]
        lo40 = int(np.floor(req_b * cons["p_low"][40]))
        for n40 in range(lo40, req_b + 1):
            nv = {10: req_b, 25: req_b, 40: n40}
            assert W.hypothesis_power(W.PowerInput(dict(W.H1B, n_nominal=req_b), nv))["bound"] >= W.TARGET


def test_manifest_rejects_selective_budget_duplicate_weights_path_traversal_partial_and_blanks(tmp_path):
    run_root = tmp_path / "run"
    run_root.mkdir()
    manifest, rows = _make_manifest_and_rows(SMALL, tmp_path=run_root)

    # 1. Selective budget increase on a single model (forbidden by Remark 1)
    m_sel = json.loads(json.dumps(manifest))
    m_sel["models"][0]["budget_steps"] = 200_000
    m_sel["models"][0]["actual_steps"] = 200_000
    with pytest.raises(DesignCompletenessError, match="non-uniform budget_steps"):
        validate_model_manifest(rows, m_sel, SMALL)

    # 2. Config budget_steps / config_sha256 mismatch
    with pytest.raises(DesignCompletenessError, match="budget_steps"):
        validate_model_manifest(rows, manifest, SMALL, expected_budget_steps=200_000)
    with pytest.raises(DesignCompletenessError, match="config_sha256"):
        validate_model_manifest(rows, manifest, SMALL, expected_config_sha256=_sha("other_cfg"))

    # 3. Duplicate weights_sha256 across distinct Mode B units (same Q tensors in two .npz files)
    m_dup_w = json.loads(json.dumps(manifest))
    r_dup_w = json.loads(json.dumps(rows))
    b_recs = [m for m in m_dup_w["models"] if m["arm"] == "B"]
    b_recs[1]["weights_sha256"] = b_recs[0]["weights_sha256"]
    for r in r_dup_w:
        if r["unit"] == b_recs[1]["unit"]:
            r["weights_sha256"] = b_recs[0]["weights_sha256"]
    with pytest.raises(DesignCompletenessError, match="duplicate weights_sha256"):
        validate_model_manifest(r_dup_w, m_dup_w, SMALL)

    # 4. Path traversal outside run_root
    outside = tmp_path / "outside.npz"
    outside.write_bytes(b"outside")
    m_trav = json.loads(json.dumps(manifest))
    r_trav = json.loads(json.dumps(rows))
    m_trav["models"][0]["checkpoint_path"] = "../outside.npz"
    m_trav["models"][0]["model_sha256"] = hashlib.sha256(b"outside").hexdigest()
    for r in r_trav:
        if r["unit"] == m_trav["models"][0]["unit"]:
            r["checkpoint_path"] = "../outside.npz"
            r["model_sha256"] = m_trav["models"][0]["model_sha256"]
    with pytest.raises(DesignCompletenessError, match="relative path inside run_root"):
        validate_model_manifest(r_trav, m_trav, SMALL, run_root=run_root, verify_files=True)

    # 5. Blank weights_sha256 / model_id / checkpoint_path in episode row must NOT silently bypass
    for col in ("weights_sha256", "model_id", "checkpoint_path"):
        r_blank = json.loads(json.dumps(rows))
        r_blank[0][col] = ""
        with pytest.raises(DesignCompletenessError, match=col):
            validate_model_manifest(r_blank, manifest, SMALL)

    # 6. Partial manifest (total_completed_runs < total_expected_runs) rejected in main spec
    m_part = json.loads(json.dumps(manifest))
    m_part["total_expected_runs"] = len(manifest["models"]) + 5
    with pytest.raises(DesignCompletenessError, match="incomplete manifest"):
        validate_model_manifest(rows, m_part, SMALL)


def test_compromise_hardening_split_isolation_tampered_artifact_and_three_way_tie():
    # 1. Non-dev seeds (validation 10_000, pilot 900_000) rejected by select_rho_on_dev
    for bad_base in (10_000, 900_000, 1_000_000):
        bad_rows = _dev_rows_for_compromise(
            {10: {0.4: dict(events=[0] * 2, v_eff=20.0, jerk_rms=2.0, R_int=0.1),
                  0.6: dict(events=[0] * 2, v_eff=19.0, jerk_rms=2.0, R_int=0.2),
                  1.0: dict(events=[0] * 2, v_eff=18.0, jerk_rms=2.0, R_int=0.3)}},
            n_ep=3, n_units=2, seed_base=bad_base,
        )
        with pytest.raises(C.CompromiseSelectionError, match="outside dev seed range"):
            C.select_rho_on_dev(bad_rows, spec=DesignSpec(densities=(10,), n_units=2))

    # 2. Reused Mode B unit across rho and unequal scenario sets rejected on dev
    dev_ok = _dev_rows_for_compromise(
        {10: {0.4: dict(events=[0] * 2, v_eff=20.0, jerk_rms=2.0, R_int=0.10),
              0.6: dict(events=[0] * 2, v_eff=20.1, jerk_rms=2.0, R_int=0.10),
              1.0: dict(events=[0] * 2, v_eff=20.1, jerk_rms=2.0, R_int=0.10)}},
        n_ep=500, n_units=2, seed_base=20_000,
    )
    # 3-way tie within |dJ| < 0.01 and identical R_int=0.10: J(0.6)==J(1.0) > J(0.4), tie in J & R_int picks larger rho=1.0
    sel_tie = C.select_rho_on_dev(dev_ok, spec=DesignSpec(densities=(10,), n_units=2))
    assert sel_tie["by_density"]["10"]["tie_break_applied"] is True
    assert sel_tie["by_density"]["10"]["tie_group_rhos"] == [0.4, 0.6, 1.0]
    assert sel_tie["by_density"]["10"]["selected_rho"] == 1.0

    # Reused Mode B unit across rho
    reused = json.loads(json.dumps(dev_ok))
    for r in reused:
        if r["rho"] == 0.6 and r["unit_seed"] == 0:
            r["unit"] = "B:10:0.4:0"
    with pytest.raises(C.CompromiseSelectionError, match="reused across multiple"):
        C.select_rho_on_dev(reused, spec=DesignSpec(densities=(10,), n_units=2))

    # Unequal scenario sets
    uneq = [r for r in dev_ok if not (r["rho"] == 0.6 and r["unit_seed"] == 1 and r["episode_seed"] == 20_499)]
    with pytest.raises(C.CompromiseSelectionError, match="inconsistent scenario set"):
        C.select_rho_on_dev(uneq, spec=DesignSpec(densities=(10,), n_units=2))

    # 3. Evaluating DEV rows as TEST is rejected
    with pytest.raises(C.CompromiseSelectionError, match="received dev episode_seed"):
        C.evaluate_selected_rho_on_test(dev_ok, sel_tie, expected_units=2)

    # 4. Tampered selected_rho.json artifacts rejected
    test_ok = _dev_rows_for_compromise(
        {10: {0.2: dict(events=[0] * 2, v_eff=28.0, jerk_rms=1.0, R_int=0.01),
              0.4: dict(events=[0] * 2, v_eff=20.0, jerk_rms=2.0, R_int=0.10),
              0.6: dict(events=[0] * 2, v_eff=19.0, jerk_rms=2.0, R_int=0.15),
              1.0: dict(events=[0] * 2, v_eff=18.0, jerk_rms=2.0, R_int=0.20)}},
        n_ep=5, n_units=2, seed_base=100_000,
    )
    # Illegal rho=0.2
    bad_02 = json.loads(json.dumps(sel_tie))
    bad_02["by_density"]["10"]["selected_rho"] = 0.2
    with pytest.raises(C.CompromiseSelectionError, match="outside allowed candidate_rhos"):
        C.evaluate_selected_rho_on_test(test_ok, bad_02, expected_units=2)

    # Contradictory no_admissible_candidate with non-null rho
    bad_fb = json.loads(json.dumps(sel_tie))
    bad_fb["by_density"]["10"]["status"] = "no_admissible_candidate"
    bad_fb["by_density"]["10"]["selected_rho"] = 0.6
    with pytest.raises(C.CompromiseSelectionError, match="inadmissible fallback"):
        C.evaluate_selected_rho_on_test(test_ok, bad_fb, expected_units=2)

    # Promoting an inadmissible candidate to selected
    bad_prom = json.loads(json.dumps(sel_tie))
    for c in bad_prom["by_density"]["10"]["candidates"]:
        if c["rho"] == 1.0:
            c["admissible"] = False
    with pytest.raises(C.CompromiseSelectionError, match="not admissible"):
        C.evaluate_selected_rho_on_test(test_ok, bad_prom, expected_units=2)

    # Missing density relative to spec
    with pytest.raises(C.CompromiseSelectionError, match="missing required densities"):
        C.evaluate_selected_rho_on_test(test_ok, sel_tie, spec=DesignSpec(densities=(10, 25), n_units=2))


def test_analysis_run_creates_missing_out_dir_verifies_config_sha_and_prints_unit_hash_table(tmp_path):
    cfg = json.loads(MAIN_CFG.read_text(encoding="utf-8"))
    cfg["densities"] = [10, 25, 40]
    cfg["n_units"] = 2
    cfg["scenario_sets"]["test"] = dict(common_start=100_000, common_count=3, b2_start=100_000, b2_count=4)
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    cfg_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

    spec = DesignSpec.from_config(cfg_path)
    manifest, rows = _make_manifest_and_rows(spec, tmp_path=tmp_path)
    manifest["config_sha256"] = cfg_sha

    ep_csv = tmp_path / "episodes.csv"
    with open(ep_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    m_path = tmp_path / "manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Non-existent nested --out directory must be created automatically
    nested_out = tmp_path / "nested" / "stats"
    rc = R.main([
        "--episodes", str(ep_csv), "--out", str(nested_out),
        "--config", str(cfg_path), "--manifest", str(m_path),
        "--run-root", str(tmp_path), "--verify-checkpoints",
        "--design", "main", "--boot", "9", "--boot-sens", "19", "--boot-diff", "50",
    ])
    assert rc == 0
    md = (nested_out / "analysis.md").read_text(encoding="utf-8")
    js = json.loads((nested_out / "analysis.json").read_text(encoding="utf-8"))
    assert "### Trained unit to model hash binding (manifest)" in md
    assert "| unit | mode | arm | D | rho_train | unit_seed | model_id | checkpoint_path | model_sha256 | weights_sha256 |" in md
    assert len(js["manifest_verification"]["unit_bindings"]) == 30
    assert all("model_sha256" in c for c in js["h1_checks"])

    # Changing config file invalidates config_sha256 match -> exit code 2
    cfg["budget_steps"] = 200_000
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    rc_bad = R.main([
        "--episodes", str(ep_csv), "--out", str(nested_out),
        "--config", str(cfg_path), "--manifest", str(m_path),
        "--run-root", str(tmp_path), "--design", "main",
        "--boot", "5", "--boot-sens", "5", "--boot-diff", "10",
    ])
    assert rc_bad == 2


def test_manifest_validates_pre_series_gate_when_present():
    manifest, rows = _make_manifest_and_rows(SMALL)
    manifest["pre_series_gate"] = {
        "mode": "approved_fixed_budget_revision",
        "passed": True,
        "gate_verdict": "FAIL_CONTINGENCY_TRIGGERED",
        "convergence_claim": False,
        "terminal_stability_verified": False,
        "budget_steps": 100_000,
        "probe_summary_sha256": _sha("probe"),
    }
    res = validate_model_manifest(rows, manifest, SMALL)
    assert res["pre_series_gate"]["passed"] is True
    assert res["pre_series_gate"]["mode"] == "approved_fixed_budget_revision"
    assert res["pre_series_gate"]["convergence_claim"] is False

    for bad_gate, pattern in (
        (None, "must be a dict"),
        ({"mode": "require_probe_pass", "passed": False}, "passed=False"),
        ({"mode": "bogus", "passed": True}, "invalid mode"),
        ({"mode": "require_probe_pass", "passed": True, "budget_steps": 200_000}, "budget_steps=200000"),
        ({"mode": "require_probe_pass", "passed": True, "probe_summary_sha256": "short"}, "invalid SHA-256"),
    ):
        m_bad = json.loads(json.dumps(manifest))
        m_bad["pre_series_gate"] = bad_gate
        with pytest.raises(DesignCompletenessError, match=pattern):
            validate_model_manifest(rows, m_bad, SMALL)
