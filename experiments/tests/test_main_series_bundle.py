"""Tests for the executable main-series bundle, dev start-state audit, exact-budget last
checkpoint rule, SHA-256 model manifest binding, Mode A single-checkpoint reuse and Mode B
per-(D, rho, seed) independence."""
import csv
import json
from pathlib import Path

import pytest

from analysis.compromise import select_rho_on_dev
from analysis.design import DesignCompletenessError, DesignSpec, validate_design_completeness, validate_model_manifest
from analysis.power import read_start_counts
from experiments.dev_starts import run_dev_start_audit
from experiments.dqn import DQN
from experiments.main_series import (CHECKPOINT_RULE, DEFAULT_CONFIG, DEFAULT_PROBE_PLAN,
                                     DEFAULT_PROBE_SUMMARY, PreSeriesGateError,
                                     build_training_catalog, evaluate_split, file_sha256,
                                     load_config, train_exact_budget, train_main_series,
                                     verify_pre_series_probe_gate, weights_sha256)

REPO = Path(__file__).resolve().parents[2]


def _make_synthetic_pass_gate(tmp_path, budget_steps):
    p = tmp_path / f"probe_pass_{budget_steps}.json"
    payload = {
        "budget_steps": int(budget_steps),
        "all_sufficient": True,
        "gate_verdict": "PASS",
        "results": [
            {
                "probe_id": "synthetic_probe_1",
                "actual_steps": int(budget_steps),
                "buffer_ok": True,
                "s_conv": {
                    "s_conv": 10,
                    "budget_sufficient": True,
                    "status": "converged",
                    "last_meets_threshold": True,
                    "n_below_threshold_after_window": 0,
                },
            }
        ],
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    return dict(
        mode="require_probe_pass",
        probe_summary_path=str(p),
        probe_plan_path=None,
    )


def test_main_series_catalog_has_105_runs_and_disjoint_seed_ranges():
    cfg, cfg_sha = load_config(DEFAULT_CONFIG)
    assert len(cfg_sha) == 64
    catalog = build_training_catalog(cfg)
    assert len(catalog) == 105
    b1 = [r for r in catalog if r["arm"] == "B1"]
    b = [r for r in catalog if r["arm"] == "B"]
    b2 = [r for r in catalog if r["arm"] == "B2"]
    assert (len(b1), len(b), len(b2)) == (15, 75, 15)

    # All run_ids, model_ids, units, and training seed blocks are strictly unique and disjoint
    assert len({r["run_id"] for r in catalog}) == 105
    assert len({r["model_id"] for r in catalog}) == 105
    assert len({r["unit"] for r in catalog}) == 105
    starts = [r["train_seed_start"] for r in catalog]
    ends = [r["train_seed_end_exclusive"] for r in catalog]
    assert min(starts) == 1_000_000
    for s0, e0, s1 in zip(starts, ends, starts[1:]):
        assert s0 < e0 <= s1

    # No overlap with validation, dev, test, pilot or budget probe blocks
    probe_plan = json.loads(DEFAULT_PROBE_PLAN.read_text(encoding="utf-8"))
    probe_starts = [c["train_seed_start"] for c in probe_plan["configurations"]]
    assert min(probe_starts) >= max(ends)
    assert len(set(probe_starts)) == len(probe_starts) == 5


def test_dev_start_audit_refuses_test_seeds_and_produces_power_compatible_csv(tmp_path):
    with pytest.raises(ValueError, match="never touch test seeds"):
        run_dev_start_audit(tmp_path / "bad", densities=(10,), seed_start=100_000, seed_count=2)

    summary, csv_path, summary_path = run_dev_start_audit(
        tmp_path / "dev_mini", densities=(10, 25), seed_start=20_000, seed_count=2,
        workers=1, env_config=dict(warmup=2.0),
    )
    assert csv_path.exists() and summary_path.exists()
    assert summary["total_start_states"] == 4
    counts = read_start_counts(csv_path)
    assert counts[10][0] == 2 and counts[25][0] == 2


def test_exact_budget_last_checkpoint_on_variable_length_baseline2_has_zero_overshoot(tmp_path):
    spec = {
        "run_id": "test_b2_exact",
        "arm": "B2",
        "D": 25,
        "rho_train": None,
        "shield_on": False,
        "reward_kind": "RS",
        "unit_seed": 42,
        "train_seed_start": 25_000_000,
        "budget_steps": 90,
    }
    sm = train_exact_budget(
        spec,
        tmp_path / "run",
        tmp_path / "val_cache",
        env_config=dict(warmup=2.0, duration=10),
        dqn_hyperparameters=dict(batch_size=16, learning_starts=20),
        val_cfg=dict(every=30, scenario_start=10_000, scenario_count=2, window=3,
                     max_sufficient_step=60, exact_step=True),
        save_model=True,
        verify_buffer=True,
        log_fn=lambda _m: None,
    )
    assert sm["actual_steps"] == 90
    assert sm["actual_updates"] == 71
    assert sm["checkpoint_rule"] == CHECKPOINT_RULE
    assert [r["step"] for r in sm["val_history"]] == [30, 60, 90]
    assert [r["nominal_step"] for r in sm["val_history"]] == [30, 60, 90]
    assert sm["buffer_check"]["bad"] == {"start": 0, "inner": 0, "next": 0}
    assert sm["buffer_check"]["max_dR"] < 1e-12

    ckpt = Path(sm["checkpoint_path"])
    assert ckpt.exists()
    assert file_sha256(ckpt) == sm["model_sha256"]
    loaded = DQN.load(ckpt)
    assert loaded.steps == 90 and loaded.updates == 71
    assert weights_sha256(loaded) == sm["weights_sha256"]


def test_mini_main_series_end_to_end_manifest_mode_a_reuse_and_mode_b_independence(tmp_path):
    """End-to-end executable bundle test:
    train mini main series -> manifest.json -> eval-dev -> select-rho -> eval-test ->
    validate_design_completeness + validate_model_manifest(verify_files=True)."""
    base_cfg, _ = load_config(DEFAULT_CONFIG)
    mini_cfg = json.loads(json.dumps(base_cfg))
    mini_cfg["densities"] = [10]
    mini_cfg["rhos_all"] = [0.4, 0.6]
    mini_cfg["rhos_h23"] = [0.4, 0.6]
    mini_cfg["rhos_h1a"] = [0.6]
    mini_cfg["rhos_descriptive"] = []
    mini_cfg["training_seeds"] = [42, 101]
    mini_cfg["n_units"] = 2
    mini_cfg["budget_steps"] = 30
    mini_cfg["total_training_runs"] = 8  # 2 B1 + 4 B (2 rho x 2 seed) + 2 B2
    mini_cfg["env_config"] = dict(lanes_count=4, duration=4, warmup=2.0, insert_zone=100.0, max_removed=2)
    mini_cfg["dqn_hyperparameters"]["batch_size"] = 8
    mini_cfg["dqn_hyperparameters"]["learning_starts"] = 10
    mini_cfg["scenario_sets"]["validation"] = dict(
        start=10_000, count=1, every=15, window=2, rel_threshold=0.95,
        max_sufficient_step=15, exact_step=True, epsilon=0.0,
    )
    mini_cfg["scenario_sets"]["dev"] = dict(start=20_000, count=2)
    mini_cfg["scenario_sets"]["test"] = dict(
        common_start=100_000, common_count=2, b2_start=100_000, b2_count=3,
    )
    mini_cfg["pre_series_gate"] = _make_synthetic_pass_gate(tmp_path, budget_steps=30)
    cfg_path = tmp_path / "mini_config.json"
    cfg_path.write_text(json.dumps(mini_cfg), encoding="utf-8")

    run_root = tmp_path / "series"
    manifest, mpath = train_main_series(cfg_path, run_root, workers=1, allow_dirty=True)
    assert mpath.exists()
    assert manifest["total_completed_runs"] == 8
    assert manifest["checkpoint_rule"] == CHECKPOINT_RULE
    assert manifest["pre_series_gate"]["passed"] is True
    assert manifest["pre_series_gate"]["gate_verdict"] == "PASS"
    # Per-run summary.json also records pre_series_gate (matches MAIN_SERIES_RUNBOOK.md)
    first_sm = json.loads((run_root / "models" / manifest["models"][0]["run_id"] / "summary.json").read_text(encoding="utf-8"))
    assert first_sm["pre_series_gate"]["passed"] is True
    assert first_sm["pre_series_gate"]["gate_verdict"] == "PASS"
    failed_log = json.loads((run_root / "failed_runs.json").read_text(encoding="utf-8"))
    assert failed_log["total_failed"] == 0 and failed_log["failures"] == []

    # Resume check: re-running train_main_series skips already completed runs identically
    manifest2, _ = train_main_series(cfg_path, run_root, workers=1, allow_dirty=True)
    assert [m["model_sha256"] for m in manifest2["models"]] == [m["model_sha256"] for m in manifest["models"]]

    # Evaluate dev & test (also verify parallel workers=2 matches sequential workers=1 bit-for-bit)
    dev_rows, dev_csv = evaluate_split(cfg_path, run_root, "dev", run_root / "dev_episodes.csv", workers=1)
    dev_rows_par, _ = evaluate_split(cfg_path, run_root, "dev", run_root / "dev_episodes_par.csv", workers=2)
    assert dev_rows == dev_rows_par
    test_rows, test_csv = evaluate_split(cfg_path, run_root, "test", run_root / "test_episodes.csv", workers=2)
    assert dev_csv.exists() and test_csv.exists()

    # Check Mode A single-checkpoint reuse across rho AND Mode B distinct hashes per (D, rho, seed)
    for split_rows in (dev_rows, test_rows):
        a42_04 = {r["model_sha256"] for r in split_rows if r["mode"] == "A" and r["unit_seed"] == 42 and r["rho"] == 0.4}
        a42_06 = {r["model_sha256"] for r in split_rows if r["mode"] == "A" and r["unit_seed"] == 42 and r["rho"] == 0.6}
        assert len(a42_04) == 1 and a42_04 == a42_06

        b42_04 = {r["model_sha256"] for r in split_rows if r["mode"] == "B" and r["unit_seed"] == 42 and r["rho"] == 0.4}
        b42_06 = {r["model_sha256"] for r in split_rows if r["mode"] == "B" and r["unit_seed"] == 42 and r["rho"] == 0.6}
        assert len(b42_04) == 1 and len(b42_06) == 1 and b42_04 != b42_06
        assert b42_04 != a42_04 and b42_06 != a42_06

    # Validate test CSV read back from disk against DesignSpec.from_config and manifest.json (with disk re-hashing!)
    spec = DesignSpec.from_config(cfg_path)
    with open(test_csv, newline="", encoding="utf-8") as fh:
        disk_test_rows = list(csv.DictReader(fh))
    # Protocol diagnostic columns (TTC/collision penalties, abort_ignored, unsafe_start, n_removed) are preserved
    for col in ("ttc_pen", "col_pen", "abort_ignored", "unsafe_start", "unsafe_start_lane", "n_removed"):
        assert col in disk_test_rows[0]
    assert validate_design_completeness(disk_test_rows, spec) is None
    vsum = validate_model_manifest(disk_test_rows, manifest, spec, run_root=run_root, verify_files=True)
    assert vsum["verified"] is True
    assert vsum["pre_series_gate"]["passed"] is True
    assert vsum["mode_a_unique_hashes"] == 2
    assert vsum["mode_b_unique_hashes"] == 4
    assert vsum["b2_unique_hashes"] == 2
    assert vsum["files_verified"] == 8

    # Dev selection runs cleanly on dev_episodes.csv (with 2 episodes, H1a is insufficient -> no_admissible_candidate)
    with open(dev_csv, newline="", encoding="utf-8") as fh:
        disk_dev_rows = list(csv.DictReader(fh))
    sel = select_rho_on_dev(disk_dev_rows, spec=spec, candidate_rhos=(0.4, 0.6), expected_units=2)
    assert sel["by_density"]["10"]["status"] == "no_admissible_candidate"
    assert sel["by_density"]["10"]["selected_rho"] is None

    # Tampering a checkpoint on disk must be caught by manifest verification
    ckpt_b = run_root / next(m["checkpoint_path"] for m in manifest["models"] if m["arm"] == "B")
    ckpt_b.write_bytes(b"corrupted")
    with pytest.raises(DesignCompletenessError, match="on-disk SHA-256 mismatch"):
        validate_model_manifest(disk_test_rows, manifest, spec, run_root=run_root, verify_files=True)


def test_catalog_rho_formatting_keeps_1_0_consistently():
    cfg, _ = load_config(DEFAULT_CONFIG)
    catalog = build_training_catalog(cfg)
    b10 = [r for r in catalog if r["arm"] == "B" and r["D"] == 10 and r["rho_train"] == 1.0 and r["unit_seed"] == 42]
    assert len(b10) == 1
    assert b10[0]["run_id"] == "B_D10_rho1.0_s42"
    assert b10[0]["model_id"] == "B:10:1.0:42"
    assert b10[0]["unit"] == "B:10:1.0:42"


def test_multiprocess_train_resume_corrupted_exclusion_b1_eval_and_npz_weights_verification(tmp_path):
    """Covers multiprocess train_main_series (workers=2 vs workers=1 bit-identical), exclusion of
    corrupted non-selected checkpoints on partial resume, config_sha256 guard in evaluate_split,
    companion unshielded Baseline 1 evaluation (--b1-out), select-rho --config CLI, and on-disk
    .npz Q-network tensor weights_sha256 verification."""
    from experiments.main_series import main as ms_main

    base_cfg, _ = load_config(DEFAULT_CONFIG)
    mini_cfg = json.loads(json.dumps(base_cfg))
    mini_cfg["densities"] = [10]
    mini_cfg["rhos_all"] = [0.4, 1.0]
    mini_cfg["rhos_h23"] = [0.4, 1.0]
    mini_cfg["rhos_h1a"] = [1.0]
    mini_cfg["rhos_descriptive"] = []
    mini_cfg["training_seeds"] = [42, 101]
    mini_cfg["n_units"] = 2
    mini_cfg["budget_steps"] = 20
    mini_cfg["total_training_runs"] = 8  # 2 B1 + 4 B (0.4, 1.0 x 2 seeds) + 2 B2
    mini_cfg["env_config"] = dict(lanes_count=4, duration=4, warmup=2.0, insert_zone=100.0, max_removed=2)
    mini_cfg["dqn_hyperparameters"]["batch_size"] = 8
    mini_cfg["dqn_hyperparameters"]["learning_starts"] = 10
    mini_cfg["scenario_sets"]["validation"] = dict(
        start=10_000, count=1, every=10, window=2, rel_threshold=0.95,
        max_sufficient_step=10, exact_step=True, epsilon=0.0,
    )
    mini_cfg["scenario_sets"]["dev"] = dict(start=20_000, count=2)
    mini_cfg["scenario_sets"]["test"] = dict(
        common_start=100_000, common_count=2, b2_start=100_000, b2_count=3,
    )
    mini_cfg["compromise_selection"]["candidate_rhos"] = [0.4, 1.0]
    mini_cfg["pre_series_gate"] = _make_synthetic_pass_gate(tmp_path, budget_steps=20)
    cfg_path = tmp_path / "mini_mp.json"
    cfg_path.write_text(json.dumps(mini_cfg), encoding="utf-8")

    root_seq = tmp_path / "seq"
    root_par = tmp_path / "par"
    m_seq, _ = train_main_series(cfg_path, root_seq, workers=1, allow_dirty=True)
    m_par, _ = train_main_series(cfg_path, root_par, workers=2, allow_dirty=True)
    assert [m["weights_sha256"] for m in m_seq["models"]] == [m["weights_sha256"] for m in m_par["models"]]
    assert any(m["run_id"] == "B_D10_rho1.0_s42" for m in m_par["models"])

    # Evaluate test WITH companion unshielded Baseline 1 table (--b1-out)
    test_csv = root_par / "test.csv"
    b1_csv = root_par / "baseline1_test.csv"
    test_rows, _ = evaluate_split(cfg_path, root_par, "test", test_csv, workers=2, b1_out=b1_csv)
    assert b1_csv.exists()
    with open(b1_csv, newline="", encoding="utf-8") as fh:
        b1_rows = list(csv.DictReader(fh))
    assert len(b1_rows) == 2 * 2  # 2 seeds x 2 common scenarios
    assert all(r["mode"] == "B1" and int(r["N_blocked"]) == 0 and float(r["R_int"]) == 0.0 for r in b1_rows)
    # Baseline 1 unshielded rows must share exact model_sha256 with Mode A for each seed
    for us in (42, 101):
        sha_a = {r["model_sha256"] for r in test_rows if r["mode"] == "A" and r["unit_seed"] == us}
        sha_b1 = {r["model_sha256"] for r in b1_rows if int(r["unit_seed"]) == us}
        assert len(sha_a) == 1 and sha_a == sha_b1

    # On-disk verification confirms BOTH raw file SHA-256 and .npz Q-network tensor weights_sha256
    spec = DesignSpec.from_config(cfg_path)
    with open(test_csv, newline="", encoding="utf-8") as fh:
        disk_test = list(csv.DictReader(fh))
    vsum = validate_model_manifest(
        disk_test, m_par, spec, run_root=root_par, verify_files=True,
        expected_config_sha256=file_sha256(cfg_path), expected_budget_steps=20,
        require_complete_manifest=True,
    )
    assert vsum["files_verified"] == 8 and vsum["weights_verified"] == 8

    # select-rho CLI respects --config (candidate_rhos=[0.4, 1.0], densities=[10])
    dev_csv = root_par / "dev.csv"
    evaluate_split(cfg_path, root_par, "dev", dev_csv, workers=1)
    assert ms_main(["select-rho", "--config", str(cfg_path), "--dev-episodes", str(dev_csv),
                    "--out", str(root_par / "dev_sel")]) == 0
    sel_out = json.loads((root_par / "dev_sel" / "selected_rho.json").read_text(encoding="utf-8"))
    assert sel_out["criterion"]["candidate_rhos"] == [0.4, 1.0]
    assert list(sel_out["by_density"]) == ["10"]

    # Corrupting a non-selected checkpoint must EXCLUDE it from manifest on partial resume
    bad_rec = m_seq["models"][0]
    other_rec = m_seq["models"][1]
    (root_seq / bad_rec["checkpoint_path"]).write_bytes(b"BROKEN_NPZ")
    m_partial, _ = train_main_series(cfg_path, root_seq, workers=1, run_ids=[other_rec["run_id"]], allow_dirty=True)
    assert all(m["run_id"] != bad_rec["run_id"] for m in m_partial["models"])
    assert m_partial["total_completed_runs"] == 7

    # Changing config_sha256 must make evaluate_split refuse the stale manifest
    cfg_mut = tmp_path / "mini_mut.json"
    mini_mut = json.loads(json.dumps(mini_cfg))
    mini_mut["budget_steps"] = 40
    cfg_mut.write_text(json.dumps(mini_mut), encoding="utf-8")
    with pytest.raises(RuntimeError, match="config_sha256"):
        evaluate_split(cfg_mut, root_par, "dev", tmp_path / "should_fail.csv", workers=1)


def test_train_refuses_saved_fail_contingency_triggered_probe_without_starting_training(tmp_path, capsys):
    """train MUST explicitly fail under require_probe_pass on the saved FAIL_CONTINGENCY_TRIGGERED
    probe report (even on a clean commit or with --allow-dirty) and create zero output artifacts."""
    from experiments.main_series import main as ms_main

    saved_probe = json.loads(DEFAULT_PROBE_SUMMARY.read_text(encoding="utf-8"))
    assert saved_probe["gate_verdict"] == "FAIL_CONTINGENCY_TRIGGERED"
    assert saved_probe["all_sufficient"] is False

    base_cfg, _ = load_config(DEFAULT_CONFIG)
    blocked_cfg = json.loads(json.dumps(base_cfg))
    blocked_cfg["pre_series_gate"]["mode"] = "require_probe_pass"
    blocked_cfg["pre_series_gate"]["protocol_revision"]["status"] = "pending_approval"
    blocked_cfg["pre_series_gate"]["protocol_revision"]["approved_by"] = None
    blocked_cfg["pre_series_gate"]["protocol_revision"]["approved_date"] = None
    blocked_cfg["pre_series_gate"]["protocol_revision"]["approved_probe_summary_sha256"] = None
    blocked_cfg_path = tmp_path / "blocked_main_series.json"
    blocked_cfg_path.write_text(json.dumps(blocked_cfg), encoding="utf-8")

    out_dir = tmp_path / "blocked_main_series"
    with pytest.raises(PreSeriesGateError, match="FAIL_CONTINGENCY_TRIGGERED"):
        train_main_series(blocked_cfg_path, out_dir, workers=1, allow_dirty=True)
    assert not out_dir.exists()

    rc = ms_main(["train", "--config", str(blocked_cfg_path), "--out", str(out_dir)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "FAIL_CONTINGENCY_TRIGGERED" in err
    assert "probe_B1_D25_s42" in err and "probe_B2_D25_s42" in err
    assert "pending_approval" in err
    assert not out_dir.exists()

    # `train` has NO CLI flag to override or bypass the probe summary path
    with pytest.raises(SystemExit) as exc_cli:
        ms_main(["train", "--config", str(blocked_cfg_path), "--out", str(out_dir),
                 "--probe-summary", str(DEFAULT_PROBE_SUMMARY)])
    assert exc_cli.value.code == 2
    assert not out_dir.exists()

    # `plan` remains usable for inspection and clearly reports gate=BLOCKED when unapproved
    rc_plan = ms_main(["plan", "--config", str(blocked_cfg_path)])
    out_plan = capsys.readouterr().out
    assert rc_plan == 0
    assert "gate=BLOCKED" in out_plan and "FAIL_CONTINGENCY_TRIGGERED" in out_plan


def test_pre_series_probe_gate_guardrails(tmp_path):
    """Verify fail-closed checks: missing report, out-of-repo path escape, tampered PASS / status /
    buffer_ok / actual_steps, budget mismatch, plan hash/panel/budget mismatch, and strict approval
    requirements for approved_fixed_budget_revision."""
    raw_cfg, _ = load_config(DEFAULT_CONFIG)
    cfg = json.loads(json.dumps(raw_cfg))
    cfg["pre_series_gate"]["mode"] = "require_probe_pass"
    cfg["pre_series_gate"]["protocol_revision"]["status"] = "pending_approval"
    cfg["pre_series_gate"]["protocol_revision"]["approved_by"] = None
    cfg["pre_series_gate"]["protocol_revision"]["approved_date"] = None
    cfg["pre_series_gate"]["protocol_revision"]["approved_probe_summary_sha256"] = None

    def _cfg_with_summary(path, **gate_extra):
        c = json.loads(json.dumps(cfg))
        c["pre_series_gate"]["probe_summary_path"] = str(path)
        c["pre_series_gate"].update(gate_extra)
        return c

    # 1. Missing report and path escape outside repository root (require_in_repo=True)
    with pytest.raises(PreSeriesGateError, match="escapes repository root"):
        verify_pre_series_probe_gate(_cfg_with_summary(tmp_path / "outside.json"), require_in_repo=True)
    with pytest.raises(PreSeriesGateError, match="not found"):
        verify_pre_series_probe_gate(_cfg_with_summary(tmp_path / "missing.json"), require_in_repo=False)

    # 2. Tampered verdict='PASS' while all_sufficient=False or a result failed
    tampered = json.loads(DEFAULT_PROBE_SUMMARY.read_text(encoding="utf-8"))
    tampered["gate_verdict"] = "PASS"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="probe_B1_D25_s42"):
        verify_pre_series_probe_gate(_cfg_with_summary(tampered_path), require_in_repo=False)

    tampered["all_sufficient"] = True
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="probe_B1_D25_s42"):
        verify_pre_series_probe_gate(_cfg_with_summary(tampered_path), require_in_repo=False)

    # 2b. Tampered PASS with missing actual_steps, buffer_ok=False, or s_conv > max_sufficient_step
    fake_pass = json.loads(DEFAULT_PROBE_SUMMARY.read_text(encoding="utf-8"))
    fake_pass["gate_verdict"] = "PASS"
    fake_pass["all_sufficient"] = True
    for r in fake_pass["results"]:
        r["s_conv"]["s_conv"] = 5000
        r["s_conv"]["budget_sufficient"] = True
        r["s_conv"]["status"] = "converged"
    no_steps = json.loads(json.dumps(fake_pass))
    del no_steps["results"][0]["actual_steps"]
    p_nosteps = tmp_path / "no_steps.json"
    p_nosteps.write_text(json.dumps(no_steps), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="actual_steps"):
        verify_pre_series_probe_gate(_cfg_with_summary(p_nosteps), require_in_repo=False)

    bad_buf = json.loads(json.dumps(fake_pass))
    bad_buf["results"][0]["buffer_ok"] = False
    p_badbuf = tmp_path / "bad_buf.json"
    p_badbuf.write_text(json.dumps(bad_buf), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="buffer_ok=False"):
        verify_pre_series_probe_gate(_cfg_with_summary(p_badbuf), require_in_repo=False)

    late_step = json.loads(json.dumps(fake_pass))
    late_step["results"][0]["s_conv"]["s_conv"] = 90_000  # > 85_000 in plan
    p_late = tmp_path / "late_step.json"
    p_late.write_text(json.dumps(late_step), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="s_conv=90000"):
        verify_pre_series_probe_gate(_cfg_with_summary(p_late), require_in_repo=False)

    # 2c. Terminal dip in a PASS probe sets terminal_stability_verified=False and convergence_claim=False
    dip_pass = json.loads(json.dumps(fake_pass))
    dip_pass["results"][2]["s_conv"]["last_meets_threshold"] = False
    p_dip = tmp_path / "dip_pass.json"
    p_dip.write_text(json.dumps(dip_pass), encoding="utf-8")
    dip_info = verify_pre_series_probe_gate(_cfg_with_summary(p_dip), require_in_repo=False)
    assert dip_info["passed"] is True
    assert dip_info["terminal_stability_verified"] is False
    assert dip_info["convergence_claim"] is False

    # 3. Budget mismatch (e.g. trying to train at 200k with a 100k probe)
    cfg_200k = json.loads(json.dumps(cfg))
    cfg_200k["budget_steps"] = 200_000
    with pytest.raises(PreSeriesGateError, match="does not match config budget_steps=200000"):
        verify_pre_series_probe_gate(cfg_200k)

    # 4. Dropped failing configurations from panel (caught against budget_probe_plan.json)
    dropped = json.loads(DEFAULT_PROBE_SUMMARY.read_text(encoding="utf-8"))
    dropped["gate_verdict"] = "PASS"
    dropped["all_sufficient"] = True
    dropped["results"] = [r for r in dropped["results"] if r["arm"] == "B"]
    dropped_path = tmp_path / "dropped.json"
    dropped_path.write_text(json.dumps(dropped), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="do not match registered panel"):
        verify_pre_series_probe_gate(_cfg_with_summary(dropped_path), require_in_repo=False)

    # 5. Plan SHA mismatch
    bad_plan_sha = json.loads(DEFAULT_PROBE_SUMMARY.read_text(encoding="utf-8"))
    bad_plan_sha["plan_sha256"] = "0" * 64
    bad_plan_path = tmp_path / "bad_plan.json"
    bad_plan_path.write_text(json.dumps(bad_plan_sha), encoding="utf-8")
    with pytest.raises(PreSeriesGateError, match="plan_sha256"):
        verify_pre_series_probe_gate(_cfg_with_summary(bad_plan_path), require_in_repo=False)

    # 6. approved_fixed_budget_revision fails unless fully approved, at 100k, and bound to probe SHA-256
    cfg_rev = json.loads(json.dumps(cfg))
    cfg_rev["pre_series_gate"]["mode"] = "approved_fixed_budget_revision"
    with pytest.raises(PreSeriesGateError, match="!= 'approved'"):
        verify_pre_series_probe_gate(cfg_rev)

    cfg_rev["pre_series_gate"]["protocol_revision"]["status"] = "approved"
    with pytest.raises(PreSeriesGateError, match="approved_by"):
        verify_pre_series_probe_gate(cfg_rev)

    cfg_rev["pre_series_gate"]["protocol_revision"]["approved_by"] = "protocol_review"
    cfg_rev["pre_series_gate"]["protocol_revision"]["approved_date"] = "2026-12-10"
    cfg_rev["pre_series_gate"]["protocol_revision"]["approved_probe_summary_sha256"] = "f" * 64
    with pytest.raises(PreSeriesGateError, match="approved_probe_summary_sha256"):
        verify_pre_series_probe_gate(cfg_rev)

    cfg_rev["pre_series_gate"]["protocol_revision"]["approved_probe_summary_sha256"] = file_sha256(
        DEFAULT_PROBE_SUMMARY
    )
    info = verify_pre_series_probe_gate(cfg_rev)
    assert info["passed"] is True
    assert info["mode"] == "approved_fixed_budget_revision"
    assert info["convergence_claim"] is False
    assert info["terminal_stability_verified"] is False
    assert info["gate_verdict"] == "FAIL_CONTINGENCY_TRIGGERED"
