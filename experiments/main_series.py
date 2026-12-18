"""Executable main-series bundle, exact-budget training, SHA-256 model manifest, and 100k probe.

Subcommands:
  plan             Export the frozen 105-run main-series execution plan (CSV/JSON) and commands.
  audit-dev-starts Audit all 500 dev start states per density (20 000..20 499) without opening test.
  budget-probe     Run the pre-registered 100 000-step budget-sufficiency panel in parallel.
  train            Train main-series runs (parallel queue, resume-safe, exact last checkpoint).
  eval-dev         Evaluate manifest-verified checkpoints on dev (20 000..20 499).
  select-rho       Select compromise rho*(D) strictly on dev (protocol 7.8) and freeze JSON.
  eval-test        Evaluate manifest-verified checkpoints on test (100 000..101 499).

Single-thread BLAS variables are set before NumPy import in every process (experiments/README.md).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from analysis.compromise import (criterion_from_config, format_selection_markdown,  # noqa: E402
                                 select_rho_on_dev)
from analysis.design import DesignSpec, _npz_weights_sha256, parse_rho  # noqa: E402
from experiments.dev_starts import run_dev_start_audit  # noqa: E402
from experiments.dqn import DQN  # noqa: E402
from experiments.env import make_env, reset_cached  # noqa: E402
from experiments.generator import SPEED_SEEN  # noqa: E402
from experiments.metrics import VAL_HISTORY_COLUMNS, ValidationSchedule  # noqa: E402
from experiments.pilot import (check_transitions, machine_journal, to_json, totals,  # noqa: E402
                               write_csv)
from experiments.runner import run_episode  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs" / "main_series.json"
DEFAULT_PROBE_PLAN = REPO / "configs" / "budget_probe_plan.json"
DEFAULT_PROBE_SUMMARY = REPO / "runs" / "budget_probe_100k" / "s_conv_summary.json"
CHECKPOINT_RULE = "last_checkpoint_exact_budget_no_val_selection"
VALID_GATE_MODES = ("require_probe_pass", "approved_fixed_budget_revision")
GATE_PASS_VERDICT = "PASS"
APPROVED_REVISION_STATUS = "approved"
FIXED_BUDGET_100K_OPTION = "fixed_budget_100k_no_convergence_claim"
FIXED_BUDGET_100K_STEPS = 100_000


class PreSeriesGateError(RuntimeError):
    """Raised when main-series training is blocked by the pre-series budget probe gate."""


MAIN_EPISODE_COLUMNS = (
    "mode", "D", "rho", "unit", "unit_seed", "episode_seed",
    "model_id", "checkpoint_path", "model_sha256", "weights_sha256",
    "correct_start", "unsafe_start", "unsafe_start_lane", "n_removed",
    "rho_cls", "crashed", "crash_category", "crash_intercept", "crash_sup_active", "crash_rear",
    "h1_event", "steps", "E", "intercept", "takeover", "abort", "abort_ignored", "fallback",
    "ttc_events", "ttc_pen", "col_pen",
    "N_att", "N_blocked", "N_busy", "N_no_lane", "N_att_int",
    "N_exec", "N_exec_int", "N_exec_other", "masked", "R_int",
    "v_eff", "jerk_rms", "jerk_rms_smooth", "jerk_jumps", "shield_cfg",
    "L_target", "delta_x", "t_reach_L", "t_travel_pen", "completed", "survived",
    "n_cutin", "n_cutin_frames", "density_start", "density_mean", "density_min",
    "n_outside_mean", "n_outside_max", "n_deficit_mean",
)

MANIFEST_CSV_COLUMNS = (
    "run_index", "run_id", "arm", "unit", "model_id", "D", "rho_train", "unit_seed",
    "train_seed_start", "budget_steps", "actual_steps", "actual_updates", "episodes",
    "checkpoint_rule", "checkpoint_path", "model_sha256", "weights_sha256",
    "s_conv", "s_conv_status", "budget_sufficient",
    "last_delta_x", "last_meets_threshold", "n_below_threshold_after_window",
    "git_commit",
)


# ---------------------------------------------------------------------- hashing & git helpers
def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_sha256(agent):
    """Deterministic SHA-256 over the ordered Q-network parameter tensors (little-endian float64)."""
    h = hashlib.sha256()
    for i, p in enumerate(agent.params):
        arr = np.ascontiguousarray(np.asarray(p, dtype="<f8"))
        h.update(f"q{i}:{arr.shape}:".encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


def git_state(repo=REPO):
    def _run(cmd):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=repo, check=False)
            return r.stdout.strip()
        except OSError:
            return ""

    head = _run(["git", "rev-parse", "HEAD"]) or "unknown"
    short = _run(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]) or "unknown"
    status = _run(["git", "status", "--porcelain"])
    return {"commit": head, "commit_short": short, "branch": branch, "dirty": bool(status)}


def load_config(path=DEFAULT_CONFIG):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")), file_sha256(p)


def _atomic_write_text(path, text):
    """Write text atomically via a PID-scoped temporary file + os.replace."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _fmt_rho(rho):
    return "" if rho is None else str(float(rho))


# ---------------------------------------------------------------------- 105-run catalog
def build_training_catalog(cfg):
    """Deterministic ordered catalog of all 105 main-series training runs.

    Ordering:
      0..14   Baseline 1 (B1:D:seed) -> frozen weights reused identically across all rho in Mode A;
      15..89  Proposed Mode B (B:D:rho:seed) -> separate training run per (D, rho, seed);
      90..104 Baseline 2 (B2:D:seed) -> reward shaping R_RS, no filter.
    Each run receives a disjoint block of `stride_per_run` episode seeds starting at `base_seed`.
    """
    densities = [int(d) for d in cfg["densities"]]
    rhos_all = [float(r) for r in cfg["rhos_all"]]
    seeds = [int(s) for s in cfg["training_seeds"]]
    base = int(cfg["scenario_sets"]["train"]["base_seed"])
    stride = int(cfg["scenario_sets"]["train"]["stride_per_run"])
    budget = int(cfg["budget_steps"])

    runs = []
    idx = 0
    for D in densities:
        for us in seeds:
            runs.append({
                "run_index": idx,
                "run_id": f"B1_D{D}_s{us}",
                "arm": "B1",
                "model_id": f"B1:{D}:{us}",
                "unit": f"A:{D}:{us}",
                "D": D,
                "rho_train": None,
                "shield_on": False,
                "reward_kind": "Rv",
                "unit_seed": us,
                "train_seed_start": base + idx * stride,
                "train_seed_end_exclusive": base + (idx + 1) * stride,
                "budget_steps": budget,
                "eval_mode_a_rhos": list(rhos_all),
            })
            idx += 1

    for D in densities:
        for rho in rhos_all:
            for us in seeds:
                rtag = _fmt_rho(rho)
                runs.append({
                    "run_index": idx,
                    "run_id": f"B_D{D}_rho{rtag}_s{us}",
                    "arm": "B",
                    "model_id": f"B:{D}:{rtag}:{us}",
                    "unit": f"B:{D}:{rtag}:{us}",
                    "D": D,
                    "rho_train": rho,
                    "shield_on": True,
                    "reward_kind": "Rv",
                    "unit_seed": us,
                    "train_seed_start": base + idx * stride,
                    "train_seed_end_exclusive": base + (idx + 1) * stride,
                    "budget_steps": budget,
                })
                idx += 1

    for D in densities:
        for us in seeds:
            runs.append({
                "run_index": idx,
                "run_id": f"B2_D{D}_s{us}",
                "arm": "B2",
                "model_id": f"B2:{D}:{us}",
                "unit": f"B2:{D}:{us}",
                "D": D,
                "rho_train": None,
                "shield_on": False,
                "reward_kind": "RS",
                "unit_seed": us,
                "train_seed_start": base + idx * stride,
                "train_seed_end_exclusive": base + (idx + 1) * stride,
                "budget_steps": budget,
            })
            idx += 1

    expected = int(cfg["total_training_runs"])
    if len(runs) != expected:
        raise ValueError(f"catalog built {len(runs)} runs, expected {expected}")
    return runs


# ---------------------------------------------------------------------- exact-budget training
def prewarm_validation_cache(densities, scenario_ids, cache_dir, env_config=None):
    """Pre-compute the fixed validation start states once per D before spawning parallel workers."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for D in sorted({int(d) for d in densities}):
        env = make_env(D=D, **(env_config or {}))
        for s in scenario_ids:
            reset_cached(env, int(s), str(cache_dir))


def train_exact_budget(run_spec, out_dir, val_cache_dir, *, env_config=None, dqn_hyperparameters=None,
                       val_cfg=None, save_model=True, verify_buffer=True, config_sha256=None,
                       gate_info=None, log_fn=None):
    """Train one DQN unit to EXACTLY `budget_steps` decision steps with exact-step validation.

    Last-checkpoint rule (`last_checkpoint_exact_budget_no_val_selection`):
      * episodes use unique seeds `train_seed_start + ep` (never cycled, never cached to disk);
      * the final episode is capped via `max_steps = budget_steps - agent.steps`, guaranteeing
        `agent.steps == budget_steps` with zero overshoot even for crashing Baseline 1/2 episodes;
      * exact-step validation runs on a separate `val_env` using pre-cached fixed validation
        scenarios (`10 000..10 019`) without disturbing training state or RNG;
      * validation checkpoints NEVER select or overwrite weights; exclusively the final checkpoint
        at `agent.steps == budget_steps` is written to `final_model.npz` (when `save_model=True`),
        and both `model_sha256` (file SHA-256) and `weights_sha256` (Q-network weights SHA-256)
        are recorded.
    """
    log = log_fn or (lambda msg: print(msg, flush=True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    D = int(run_spec["D"])
    rho = run_spec.get("rho_train", run_spec.get("rho"))
    rho_env = 0.6 if rho is None else float(rho)
    shield_on = bool(run_spec["shield_on"])
    reward_kind = str(run_spec["reward_kind"])
    unit_seed = int(run_spec["unit_seed"])
    train_seed_start = int(run_spec["train_seed_start"])
    budget_steps = int(run_spec["budget_steps"])
    run_id = str(run_spec.get("run_id", run_spec.get("probe_id", "run")))

    env_cfg = dict(env_config or {})
    dqn_cfg = dict(dqn_hyperparameters or {})
    dqn_cfg["seed"] = unit_seed
    if "hidden" in dqn_cfg:
        dqn_cfg["hidden"] = tuple(dqn_cfg["hidden"])

    vc = dict(val_cfg or {})
    val_every = int(vc.get("every", 5_000))
    val_start = int(vc.get("scenario_start", 10_000))
    val_count = int(vc.get("scenario_count", 20))
    val_window = int(vc.get("window", 4))
    val_rel = float(vc.get("rel_threshold", 0.95))
    val_max_step = int(vc.get("max_sufficient_step", 85_000))
    val_exact = bool(vc.get("exact_step", True))
    val_scenarios = tuple(range(val_start, val_start + val_count))

    validation = ValidationSchedule(
        every=val_every,
        scenario_ids=val_scenarios,
        window=val_window,
        rel_threshold=val_rel,
        max_sufficient_step=val_max_step,
        exact_step=val_exact,
    )

    env = make_env(D=D, **env_cfg)
    val_env = make_env(D=D, **env_cfg)
    agent = DQN(**dqn_cfg)

    steps_log = [] if verify_buffer else None
    episodes = []
    val_csv = out_dir / "val_history.csv"
    ep = 0
    t0 = time.perf_counter()

    def _on_step(ep_step):
        target = validation.next_due(agent.steps)
        if target is None:
            return
        if validation.exact_step and agent.steps != target:
            raise RuntimeError(
                f"[{run_id}] validation step mismatch: agent.steps={agent.steps} != target={target}"
            )
        sample = [
            run_episode(
                val_env, agent, rho=rho_env, shield_on=shield_on,
                reward_kind=reward_kind, explore=False,
                reset=(lambda s=s: reset_cached(val_env, s, str(val_cache_dir)))
                if val_cache_dir is not None else None,
                seed=None if val_cache_dir is not None else s,
                episode=s,
            )
            for s in validation.scenario_ids
        ]
        row = validation.record(
            agent.steps, sample, nominal_step=target, episode=ep,
            episode_step=ep_step, updates=agent.updates,
        )
        write_csv(val_csv, validation.history, fieldnames=VAL_HISTORY_COLUMNS)
        elapsed = time.perf_counter() - t0
        log(
            f"[{run_id}] val step={row['step']:6d}/{budget_steps} (ep={ep:4d} k={ep_step:3d} "
            f"upd={row['updates']:6d}) dx={row['delta_x_mean']:7.2f}m "
            f"[{row['delta_x_min']:.1f}..{row['delta_x_max']:.1f}] "
            f"v_eff={row['v_eff_mean']:.2f} comp={row['comp_rate']:.2f} "
            f"wall={elapsed/60.0:.1f}m"
        )

    while agent.steps < budget_steps:
        remaining = budget_steps - agent.steps
        ep_seed = train_seed_start + ep
        c = run_episode(
            env, agent, rho=rho_env, shield_on=shield_on, reward_kind=reward_kind,
            train=True, explore=True, seed=ep_seed, episode=ep,
            steps_log=steps_log, on_step=_on_step, max_steps=remaining,
        )
        c.update(
            episode=ep, seed=ep_seed, total_steps=agent.steps,
            epsilon=agent.epsilon(), buffer=agent.buffer.size, loss=agent.last_loss,
        )
        episodes.append(c)
        ep += 1

    wall_s = time.perf_counter() - t0
    if agent.steps != budget_steps:
        raise RuntimeError(
            f"[{run_id}] exact-budget invariant violated: agent.steps={agent.steps} != {budget_steps}"
        )

    w_sha = weights_sha256(agent)
    ckpt_path = out_dir / "final_model.npz"
    if save_model:
        agent.save(ckpt_path)
        m_sha = file_sha256(ckpt_path)
        ckpt_rel = str(ckpt_path)
    else:
        with tempfile.TemporaryDirectory(prefix="rss_hash_") as td:
            tmp_npz = Path(td) / "final_model.npz"
            agent.save(tmp_npz)
            m_sha = file_sha256(tmp_npz)
        ckpt_rel = ""

    chk = None
    if verify_buffer:
        _, chk = check_transitions(agent, steps_log)

    tot = totals(episodes)
    s_conv = validation.s_conv()
    write_csv(val_csv, validation.history, fieldnames=VAL_HISTORY_COLUMNS)
    _atomic_write_text(out_dir / "s_conv.json", to_json(s_conv) + "\n")
    write_csv(out_dir / "train_episodes.csv", episodes)

    n_steps = max(tot["steps"], 1)
    timing = {
        "wall_s": wall_s,
        "env_ms": 1e3 * sum(c["t_env"] for c in episodes) / n_steps,
        "shield_ms": 1e3 * sum(c["t_shield"] for c in episodes) / n_steps,
        "policy_ms": 1e3 * sum(c["t_policy"] for c in episodes) / n_steps,
        "learn_ms": 1e3 * sum(c["t_learn"] for c in episodes) / n_steps,
    }
    gs = git_state()
    summary = {
        "run_id": run_id,
        "run_spec": run_spec,
        "config_sha256": config_sha256,
        "pre_series_gate": gate_info,
        "checkpoint_rule": CHECKPOINT_RULE,
        "checkpoint_path": ckpt_rel,
        "model_sha256": m_sha,
        "weights_sha256": w_sha,
        "actual_steps": int(agent.steps),
        "actual_updates": int(agent.updates),
        "episodes": len(episodes),
        "epsilon_final": float(agent.epsilon()),
        "loss_final": agent.last_loss,
        "val_cfg": {
            "every": val_every,
            "scenario_start": val_start,
            "scenario_count": val_count,
            "window": val_window,
            "rel_threshold": val_rel,
            "max_sufficient_step": val_max_step,
            "exact_step": val_exact,
        },
        "s_conv": s_conv,
        "val_history": validation.history,
        "train_total": tot,
        "buffer_check": chk,
        "timing": timing,
        "vmax": dict(SPEED_SEEN),
        "git": gs,
        "journal_machine": machine_journal(),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(out_dir / "summary.json", to_json(summary) + "\n")
    log(
        f"[{run_id}] DONE steps={agent.steps} updates={agent.updates} ep={len(episodes)} "
        f"s_conv={s_conv['s_conv']} ({s_conv['status']}, sufficient={s_conv['budget_sufficient']}) "
        f"weights_sha={w_sha[:12]} wall={wall_s/60.0:.1f}m"
    )
    return summary


# ---------------------------------------------------------------------- budget probe (100k)
def _probe_worker(payload):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    cfg_spec, out_dir, val_cache_dir, env_cfg, dqn_cfg, val_cfg, save_model = payload
    return train_exact_budget(
        cfg_spec,
        out_dir,
        val_cache_dir,
        env_config=env_cfg,
        dqn_hyperparameters=dqn_cfg,
        val_cfg=val_cfg,
        save_model=save_model,
        verify_buffer=True,
    )


def plot_budget_probe_curves(summaries, out_png):
    """Plot Δx_val(step) validation progress curves for all probe configurations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(summaries)
    ncols = min(3, max(1, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.2 * nrows), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)

    for ax, sm in zip(axes.ravel(), summaries):
        hist = sm["val_history"]
        sc = sm["s_conv"]
        vc = sm["val_cfg"]
        spec = sm["run_spec"]
        steps = np.array([r["step"] for r in hist], dtype=float) / 1000.0
        dx_mean = np.array([r["delta_x_mean"] for r in hist], dtype=float)
        dx_min = np.array([r["delta_x_min"] for r in hist], dtype=float)
        dx_max = np.array([r["delta_x_max"] for r in hist], dtype=float)

        ax.fill_between(steps, dx_min, dx_max, alpha=0.16, color="#1f77b4", label="min..max (20 сценариев)")
        ax.plot(steps, dx_mean, "-o", color="#1f77b4", linewidth=2.0, markersize=4.5, label="Δx_val (среднее)")

        x_max = sc.get("x_max")
        thr = sc.get("threshold")
        if thr is not None:
            ax.axhline(thr, color="#d95f02", linestyle="--", linewidth=1.3,
                       label=f"0.95·x_max = {thr:.1f} м")
        max_suf = vc["max_sufficient_step"] / 1000.0
        ax.axvline(max_suf, color="#666666", linestyle=":", linewidth=1.3,
                   label=f"порог {vc['max_sufficient_step']:,} шагов")

        s_conv = sc.get("s_conv")
        if s_conv is not None:
            col = "#1b9e77" if sc["budget_sufficient"] else "#e7298a"
            ax.axvline(s_conv / 1000.0, color=col, linestyle="-.", linewidth=1.6,
                       label=f"S_conv = {s_conv:,}")
            idx_hit = [i for i, r in enumerate(hist) if r["step"] == s_conv]
            if idx_hit:
                i0 = idx_hit[0]
                ax.scatter([steps[i0]], [dx_mean[i0]], color=col, s=60, zorder=5)

        title = spec.get("label", sm["run_id"])
        status_str = f"S_conv={s_conv:,}" if s_conv is not None else "S_conv=None"
        verdict = "PASS" if sc["budget_sufficient"] else "FAIL"
        ax.set_title(f"{title}\n{status_str} | {sc['status']} ({verdict})", fontsize=10.5)
        ax.set_xlabel("Шаги решений (тыс.)", fontsize=9.5)
        ax.set_ylabel("Средний прогресс Δx_val, м", fontsize=9.5)
        ax.grid(True, alpha=0.3)
        # Place legend in an uncluttered corner based on curve trajectory
        y_lo, y_hi = ax.get_ylim()
        y_mid = 0.5 * (y_lo + y_hi)
        half = max(1, len(dx_mean) // 2)
        if float(np.mean(dx_mean[half:])) < y_mid:
            leg_loc = "upper left"
        elif float(np.min(dx_min[half:])) < y_lo + 0.35 * (y_hi - y_lo):
            leg_loc = "lower left"
        else:
            leg_loc = "lower right"
        ax.legend(fontsize=7.8, loc=leg_loc, framealpha=0.88)

    fig.suptitle(
        "Кривые валидационного прогресса Δx_val на 20 фиксированных сценариях (10 000–10 019, ε = 0)",
        fontsize=12.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def run_budget_probe(plan_path, out_dir, *, workers=5, cache_dir=None, save_models=False,
                     budget_override=None, probe_ids=None):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    plan_sha = file_sha256(plan_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = list(plan["configurations"])
    if probe_ids:
        wanted = set(probe_ids)
        configs = [c for c in configs if c["probe_id"] in wanted]
        if not configs:
            raise ValueError(f"no probe configurations match {sorted(wanted)}")

    budget = int(plan["budget_steps"] if budget_override is None else budget_override)
    run_specs = [dict(c, run_id=c["probe_id"], budget_steps=budget) for c in configs]

    vc = dict(plan["validation"])
    if budget_override is not None and budget < vc["max_sufficient_step"]:
        vc["max_sufficient_step"] = max(vc["every"], budget - (vc["window"] - 1) * vc["every"])
    val_scenarios = tuple(range(int(vc["scenario_start"]),
                                int(vc["scenario_start"]) + int(vc["scenario_count"])))
    env_cfg = dict(plan["env_config"])
    dqn_cfg = dict(plan["dqn_hyperparameters"])

    tmp_ctx = None if cache_dir else tempfile.TemporaryDirectory(prefix="rss_budget_probe_")
    val_cache = Path(cache_dir) if cache_dir else Path(tmp_ctx.name)
    t_all = time.perf_counter()
    try:
        print(f"[budget-probe] pre-warming validation cache ({len(val_scenarios)} scenarios x "
              f"{sorted({c['D'] for c in run_specs})}) in {val_cache}", flush=True)
        prewarm_validation_cache([c["D"] for c in run_specs], val_scenarios, val_cache, env_cfg)

        payloads = [
            (spec, str(out_dir / spec["probe_id"]), str(val_cache), env_cfg, dqn_cfg, vc, save_models)
            for spec in run_specs
        ]
        summaries_by_id = {}
        n_workers = min(max(1, int(workers)), len(payloads))
        if n_workers == 1:
            for pl in payloads:
                sm = _probe_worker(pl)
                summaries_by_id[sm["run_id"]] = sm
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = {ex.submit(_probe_worker, pl): pl[0]["run_id"] for pl in payloads}
                for fut in as_completed(futs):
                    sm = fut.result()
                    summaries_by_id[sm["run_id"]] = sm
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    summaries = [summaries_by_id[spec["run_id"]] for spec in run_specs]
    wall_total = time.perf_counter() - t_all
    all_sufficient = all(bool(sm["s_conv"]["budget_sufficient"]) for sm in summaries)
    plot_path = plot_budget_probe_curves(summaries, out_dir / "progress_curves.png")

    # Combined lightweight val_history.csv across all probe configs
    combined_val = []
    for sm in summaries:
        spec = sm["run_spec"]
        for r in sm["val_history"]:
            row = dict(probe_id=sm["run_id"], arm=spec["arm"], D=spec["D"],
                       rho=_fmt_rho(spec.get("rho")), unit_seed=spec["unit_seed"], **r)
            combined_val.append(row)
    write_csv(
        out_dir / "val_history_all.csv",
        combined_val,
        fieldnames=("probe_id", "arm", "D", "rho", "unit_seed", *VAL_HISTORY_COLUMNS),
    )

    combined_sconv = {
        "plan_path": str(plan_path),
        "plan_sha256": plan_sha,
        "budget_steps": budget,
        "all_sufficient": all_sufficient,
        "gate_verdict": "PASS" if all_sufficient else "FAIL_CONTINGENCY_TRIGGERED",
        "wall_total_s": wall_total,
        "plot_path": str(plot_path.name),
        "scope_of_conclusion": plan["scope_of_conclusion"],
        "contingency_rule_if_not_met": plan["contingency_rule_if_not_met"],
        "git": git_state(),
        "results": [
            {
                "probe_id": sm["run_id"],
                "label": sm["run_spec"].get("label", sm["run_id"]),
                "arm": sm["run_spec"]["arm"],
                "D": sm["run_spec"]["D"],
                "rho": sm["run_spec"].get("rho"),
                "unit_seed": sm["run_spec"]["unit_seed"],
                "actual_steps": sm["actual_steps"],
                "actual_updates": sm["actual_updates"],
                "episodes": sm["episodes"],
                "model_sha256": sm["model_sha256"],
                "weights_sha256": sm["weights_sha256"],
                "s_conv": sm["s_conv"],
                "wall_s": sm["timing"]["wall_s"],
                "buffer_ok": (
                    sm["buffer_check"]["bad"] == {"start": 0, "inner": 0, "next": 0}
                    and sm["buffer_check"]["max_dR"] < 1e-9
                ) if sm["buffer_check"] else None,
            }
            for sm in summaries
        ],
    }
    _atomic_write_text(out_dir / "s_conv_summary.json", to_json(combined_sconv) + "\n")
    return combined_sconv


# ---------------------------------------------------------------------- pre-series probe gate
def _resolve_gate_path(raw_path, label, *, require_in_repo=True):
    p = Path(raw_path)
    resolved = p.resolve() if p.is_absolute() else (REPO / p).resolve()
    if require_in_repo and not resolved.is_relative_to(REPO.resolve()):
        raise PreSeriesGateError(
            f"{label} escapes repository root {REPO}: {raw_path!r} -> {resolved}"
        )
    return resolved


def _read_json_object(path, label):
    if not path.exists():
        raise PreSeriesGateError(f"{label} not found at {path}")
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreSeriesGateError(f"cannot read {label} {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise PreSeriesGateError(f"{label} {path} must be a JSON object, got {type(obj).__name__}")
    return obj


def _parse_strict_positive_int(value, label):
    if isinstance(value, bool) or value is None:
        raise PreSeriesGateError(f"{label} must be a positive integer, got {value!r}")
    if isinstance(value, int):
        iv = value
    elif isinstance(value, float):
        if not np.isfinite(value) or not value.is_integer():
            raise PreSeriesGateError(f"{label} must be an exact integer, got {value!r}")
        iv = int(value)
    else:
        raise PreSeriesGateError(f"{label} must be a positive integer, got {value!r}")
    if iv <= 0:
        raise PreSeriesGateError(f"{label} must be positive, got {iv!r}")
    return iv


def verify_pre_series_probe_gate(cfg, *, require_in_repo=True):
    """Enforce the pre-series budget probe gate strictly from `cfg["pre_series_gate"]`.

    Modes in `cfg["pre_series_gate"]["mode"]` (defaults to `"require_probe_pass"` when omitted):
      * `"require_probe_pass"`: requires an existing probe summary with `gate_verdict == "PASS"`,
        `all_sufficient is True`, all entries passing `budget_sufficient`, `status == "converged"`,
        `s_conv <= max_sufficient_step`, `buffer_ok != False`, exact `actual_steps == budget_steps`,
        and (unless `probe_plan_path` is explicitly null) matching `plan_sha256`, `budget_steps`,
        and full panel coverage against `budget_probe_plan.json`.
      * `"approved_fixed_budget_revision"`: permitted ONLY after explicit protocol-revision
        approval is committed in `configs/main_series.json` (`protocol_revision.status == "approved"`,
        `proposed_option == "fixed_budget_100k_no_convergence_claim"`, `budget_steps == 100 000`,
        non-empty `approved_by` / `approved_date`, and `approved_probe_summary_sha256` matching the
        saved probe summary on disk), still enforcing uniform `budget_steps` and plan integrity.

    Raises `PreSeriesGateError` (subclass of `RuntimeError`) whenever training is not allowed.
    """
    gate_cfg = cfg.get("pre_series_gate")
    if gate_cfg is None:
        gate_cfg = {}
    if not isinstance(gate_cfg, dict):
        raise PreSeriesGateError(
            f"invalid pre_series_gate section in config: expected dict, got {type(gate_cfg).__name__}"
        )

    mode = str(gate_cfg.get("mode", "require_probe_pass")).strip()
    if mode not in VALID_GATE_MODES:
        raise PreSeriesGateError(
            f"unsupported pre_series_gate.mode={mode!r}; expected one of {VALID_GATE_MODES}"
        )

    raw_summary = gate_cfg.get("probe_summary_path", DEFAULT_PROBE_SUMMARY)
    if not raw_summary:
        raise PreSeriesGateError("pre_series_gate.probe_summary_path is empty")
    summary_path = _resolve_gate_path(
        raw_summary, "pre_series_gate.probe_summary_path", require_in_repo=require_in_repo
    )
    summary = _read_json_object(summary_path, "pre-series probe summary")
    summary_sha = file_sha256(summary_path)

    cfg_budget = _parse_strict_positive_int(cfg.get("budget_steps"), "config.budget_steps")
    probe_budget = _parse_strict_positive_int(
        summary.get("budget_steps"), f"{summary_path}:budget_steps"
    )
    if probe_budget != cfg_budget:
        raise PreSeriesGateError(
            f"pre-series probe budget_steps={probe_budget} does not match config "
            f"budget_steps={cfg_budget} ({summary_path})"
        )

    results = summary.get("results")
    if not isinstance(results, list) or not results or not all(isinstance(r, dict) for r in results):
        raise PreSeriesGateError(
            f"pre-series probe summary {summary_path} must contain a non-empty list of result dicts"
        )

    # Default to DEFAULT_PROBE_PLAN when key is omitted (fail-closed); explicit null is allowed in tests.
    raw_plan = gate_cfg["probe_plan_path"] if "probe_plan_path" in gate_cfg else DEFAULT_PROBE_PLAN
    plan_sha_verified = None
    plan_max_sufficient_step = None
    if raw_plan is not None:
        if not raw_plan:
            raise PreSeriesGateError("pre_series_gate.probe_plan_path is empty")
        plan_path = _resolve_gate_path(
            raw_plan, "pre_series_gate.probe_plan_path", require_in_repo=require_in_repo
        )
        plan_obj = _read_json_object(plan_path, "pre-series probe plan")
        actual_plan_sha = file_sha256(plan_path)
        recorded_plan_sha = str(summary.get("plan_sha256") or "").strip().lower()
        if recorded_plan_sha != actual_plan_sha:
            raise PreSeriesGateError(
                f"pre-series probe summary {summary_path} plan_sha256={recorded_plan_sha!r} "
                f"does not match {plan_path} ({actual_plan_sha})"
            )
        plan_budget = _parse_strict_positive_int(
            plan_obj.get("budget_steps"), f"{plan_path}:budget_steps"
        )
        if plan_budget != probe_budget:
            raise PreSeriesGateError(
                f"pre-series probe summary budget_steps={probe_budget} does not match "
                f"probe plan budget_steps={plan_budget} ({plan_path})"
            )
        plan_val = plan_obj.get("validation")
        if isinstance(plan_val, dict) and plan_val.get("max_sufficient_step") is not None:
            plan_max_sufficient_step = _parse_strict_positive_int(
                plan_val["max_sufficient_step"], f"{plan_path}:validation.max_sufficient_step"
            )
        expected_ids = [c.get("probe_id") for c in (plan_obj.get("configurations") or []) if isinstance(c, dict)]
        actual_ids = [r.get("probe_id") for r in results]
        if not expected_ids or set(actual_ids) != set(expected_ids) or len(actual_ids) != len(expected_ids):
            raise PreSeriesGateError(
                f"pre-series probe summary {summary_path} configurations {actual_ids} "
                f"do not match registered panel {expected_ids} in {plan_path}"
            )
        plan_sha_verified = actual_plan_sha

    verdict = str(summary.get("gate_verdict") or "").strip()
    all_sufficient = summary.get("all_sufficient")
    failed_items = []
    terminal_stable = True
    for r in results:
        pid = r.get("probe_id", "<unknown>")
        r_steps = _parse_strict_positive_int(
            r.get("actual_steps"), f"probe entry {pid!r}:actual_steps"
        )
        if r_steps != probe_budget:
            raise PreSeriesGateError(
                f"pre-series probe entry {pid!r} has actual_steps={r_steps} "
                f"!= probe budget_steps={probe_budget}"
            )
        if r.get("buffer_ok") is False:
            failed_items.append(f"{pid} (buffer_ok=False)")
            continue
        sc = r.get("s_conv") if isinstance(r.get("s_conv"), dict) else {}
        sc_step = sc.get("s_conv")
        sc_status = sc.get("status")
        step_ok = (
            isinstance(sc_step, int) and not isinstance(sc_step, bool) and sc_step > 0
            and (plan_max_sufficient_step is None or sc_step <= plan_max_sufficient_step)
        )
        if sc.get("budget_sufficient") is not True or sc_status != "converged" or not step_ok:
            failed_items.append(
                f"{pid} (status={sc_status!r}, s_conv={sc_step!r})"
            )
        if sc.get("last_meets_threshold") is False or (sc.get("n_below_threshold_after_window") or 0) > 0:
            terminal_stable = False

    rev = gate_cfg.get("protocol_revision")
    rev_dict = rev if isinstance(rev, dict) else {}

    if mode == "require_probe_pass":
        if verdict != GATE_PASS_VERDICT or all_sufficient is not True or failed_items:
            rev_status = rev_dict.get("status", "none")
            rev_opt = rev_dict.get("proposed_option")
            failed_desc = ", ".join(failed_items) if failed_items else "none listed"
            raise PreSeriesGateError(
                f"Refusing to start main-series training: pre-series probe gate did not pass "
                f"(report={summary_path}, gate_verdict={verdict!r}, all_sufficient={all_sufficient!r}, "
                f"failed=[{failed_desc}], protocol_revision={rev_status!r}"
                f"{f', proposed_option={rev_opt!r}' if rev_opt else ''}). "
                f"Main-series launch is blocked until either a fresh probe passes with {GATE_PASS_VERDICT!r} "
                f"or an approved protocol revision is committed in config; no training was started."
            )
        convergence_claim = bool(terminal_stable)
    else:
        # mode == "approved_fixed_budget_revision"
        rev_status = str(rev_dict.get("status") or "").strip()
        proposed_opt = str(rev_dict.get("proposed_option") or "").strip()
        approved_by = str(rev_dict.get("approved_by") or "").strip()
        approved_date = str(rev_dict.get("approved_date") or "").strip()
        approved_sha = str(rev_dict.get("approved_probe_summary_sha256") or "").strip().lower()
        if rev_status != APPROVED_REVISION_STATUS:
            raise PreSeriesGateError(
                f"Refusing to start main-series training under approved_fixed_budget_revision: "
                f"protocol_revision.status={rev_status!r} != {APPROVED_REVISION_STATUS!r} "
                f"(report={summary_path}, gate_verdict={verdict!r})."
            )
        if proposed_opt != FIXED_BUDGET_100K_OPTION:
            raise PreSeriesGateError(
                f"Refusing to start main-series training: unsupported approved proposed_option="
                f"{proposed_opt!r}; expected {FIXED_BUDGET_100K_OPTION!r}."
            )
        if cfg_budget != FIXED_BUDGET_100K_STEPS:
            raise PreSeriesGateError(
                f"Refusing to start main-series training: {FIXED_BUDGET_100K_OPTION!r} requires "
                f"uniform budget_steps={FIXED_BUDGET_100K_STEPS}, got {cfg_budget}."
            )
        if not approved_by or not approved_date:
            raise PreSeriesGateError(
                "Refusing to start main-series training: approved_fixed_budget_revision requires "
                "non-empty protocol_revision.approved_by and protocol_revision.approved_date."
            )
        if approved_sha != summary_sha:
            raise PreSeriesGateError(
                f"Refusing to start main-series training: approved_probe_summary_sha256="
                f"{approved_sha!r} does not match {summary_path} ({summary_sha})."
            )
        convergence_claim = False

    return {
        "mode": mode,
        "passed": True,
        "convergence_claim": convergence_claim,
        "terminal_stability_verified": bool(terminal_stable and not failed_items),
        "probe_summary_path": str(summary_path),
        "probe_summary_sha256": summary_sha,
        "probe_plan_sha256": plan_sha_verified,
        "gate_verdict": verdict,
        "all_sufficient": bool(all_sufficient is True),
        "budget_steps": probe_budget,
        "protocol_revision": rev_dict,
    }


# ---------------------------------------------------------------------- main-series train / manifest
def write_manifest(out_root, cfg, cfg_sha, run_summaries, *, gate_info=None):
    """Write machine-readable manifest.json and models_manifest.csv binding every unit to SHA-256."""
    out_root = Path(out_root)
    out_resolved = out_root.resolve()
    gs = git_state()
    records = []
    for sm in sorted(run_summaries, key=lambda x: int(x["run_spec"]["run_index"])):
        sp = sm["run_spec"]
        ckpt = sm["checkpoint_path"]
        canonical_rel = Path("models") / sp["run_id"] / "final_model.npz"
        if ckpt:
            try:
                ckpt_rel = str(Path(ckpt).resolve().relative_to(out_resolved))
            except ValueError:
                ckpt_rel = str(canonical_rel) if (out_resolved / canonical_rel).exists() else ckpt
        else:
            ckpt_rel = ""
        records.append({
            "run_index": int(sp["run_index"]),
            "run_id": sp["run_id"],
            "arm": sp["arm"],
            "unit": sp["unit"],
            "model_id": sp["model_id"],
            "D": int(sp["D"]),
            "rho_train": sp.get("rho_train"),
            "unit_seed": int(sp["unit_seed"]),
            "train_seed_start": int(sp["train_seed_start"]),
            "budget_steps": int(sp["budget_steps"]),
            "actual_steps": int(sm["actual_steps"]),
            "actual_updates": int(sm["actual_updates"]),
            "episodes": int(sm["episodes"]),
            "checkpoint_rule": sm["checkpoint_rule"],
            "checkpoint_path": ckpt_rel,
            "model_sha256": sm["model_sha256"],
            "weights_sha256": sm["weights_sha256"],
            "s_conv": sm["s_conv"].get("s_conv"),
            "s_conv_status": sm["s_conv"].get("status"),
            "budget_sufficient": bool(sm["s_conv"].get("budget_sufficient")),
            "last_delta_x": sm["s_conv"].get("last_delta_x"),
            "last_meets_threshold": sm["s_conv"].get("last_meets_threshold"),
            "n_below_threshold_after_window": sm["s_conv"].get("n_below_threshold_after_window"),
            "git_commit": sm["git"]["commit"],
        })

    manifest = {
        "schema_version": 1,
        "checkpoint_rule": CHECKPOINT_RULE,
        "config_sha256": cfg_sha,
        "budget_steps": int(cfg["budget_steps"]),
        "total_expected_runs": int(cfg["total_training_runs"]),
        "total_completed_runs": len(records),
        "pre_series_gate": gate_info,
        "git": gs,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": records,
    }
    manifest_json = out_root / "manifest.json"
    _atomic_write_text(manifest_json, to_json(manifest) + "\n")
    csv_rows = [dict(r, rho_train=_fmt_rho(r["rho_train"])) for r in records]
    write_csv(out_root / "models_manifest.csv", csv_rows, fieldnames=MANIFEST_CSV_COLUMNS)
    return manifest, manifest_json


def _is_valid_completed_run(spec, rdir, cfg_sha):
    """Verify a previously saved training run directory before skipping or adding to manifest."""
    sm_path = Path(rdir) / "summary.json"
    ckpt = Path(rdir) / "final_model.npz"
    if not (sm_path.exists() and ckpt.exists()):
        return None
    try:
        sm = json.loads(sm_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if sm.get("run_id") != spec["run_id"]:
        return None
    if sm.get("checkpoint_rule") != CHECKPOINT_RULE:
        return None
    if sm.get("actual_steps") != spec["budget_steps"]:
        return None
    if (sm.get("run_spec") or {}).get("budget_steps") != spec["budget_steps"]:
        return None
    if sm.get("config_sha256") != cfg_sha:
        return None
    if file_sha256(ckpt) != sm.get("model_sha256"):
        return None
    if sm.get("weights_sha256"):
        try:
            if _npz_weights_sha256(ckpt) != sm["weights_sha256"]:
                return None
        except Exception:
            return None
    return sm


def _train_worker(payload):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    spec, run_dir, val_cache, env_cfg, dqn_cfg, val_cfg, cfg_sha, gate_info = payload
    return train_exact_budget(
        spec, run_dir, val_cache,
        env_config=env_cfg, dqn_hyperparameters=dqn_cfg, val_cfg=val_cfg,
        save_model=True, verify_buffer=True, config_sha256=cfg_sha, gate_info=gate_info,
    )


def train_main_series(config_path, out_root, *, workers=1, run_ids=None, allow_dirty=False,
                      budget_override=None, env_override=None, val_override=None, dqn_override=None):
    cfg, cfg_sha = load_config(config_path)
    if budget_override is not None:
        cfg = dict(cfg, budget_steps=int(budget_override))
        cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()
    gate_info = verify_pre_series_probe_gate(cfg, require_in_repo=not allow_dirty)

    gs = git_state()
    if gs["dirty"] and not allow_dirty:
        raise RuntimeError(
            "Refusing to run main-series training on a dirty git working tree; "
            "commit changes or pass --allow-dirty explicitly."
        )
    catalog = build_training_catalog(cfg)
    if run_ids:
        wanted = set(run_ids)
        selected = [r for r in catalog if r["run_id"] in wanted]
        if not selected:
            raise ValueError(f"no runs matched --run-ids {sorted(wanted)}")
    else:
        selected = catalog

    out_root = Path(out_root)
    models_root = out_root / "models"
    val_cache = out_root / "start_states_val"
    models_root.mkdir(parents=True, exist_ok=True)

    env_cfg = dict(cfg["env_config"], **(env_override or {}))
    dqn_cfg = dict(cfg["dqn_hyperparameters"], **(dqn_override or {}))
    vc = dict(cfg["scenario_sets"]["validation"], **(val_override or {}))
    if "scenario_start" not in vc:
        vc["scenario_start"] = int(vc["start"])
    if "scenario_count" not in vc:
        vc["scenario_count"] = int(vc["count"])
    val_scenarios = tuple(range(int(vc["scenario_start"]),
                                int(vc["scenario_start"]) + int(vc["scenario_count"])))
    prewarm_validation_cache([r["D"] for r in selected], val_scenarios, val_cache, env_cfg)

    todo = []
    summaries = []
    for spec in selected:
        rdir = models_root / spec["run_id"]
        valid_sm = _is_valid_completed_run(spec, rdir, cfg_sha)
        if valid_sm is not None:
            summaries.append(valid_sm)
            continue
        todo.append((spec, str(rdir), str(val_cache), env_cfg, dqn_cfg, vc, cfg_sha, gate_info))

    failures = []
    failures_path = out_root / "failed_runs.json"

    def _write_failures_log():
        _atomic_write_text(
            failures_path,
            to_json({
                "config_sha256": cfg_sha,
                "git": gs,
                "total_selected": len(selected),
                "total_completed": len(summaries),
                "total_failed": len(failures),
                "failures": failures,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }) + "\n",
        )

    def _record_failure(spec, exc, tb_text):
        failures.append({
            "run_id": spec["run_id"],
            "run_index": int(spec["run_index"]),
            "arm": spec["arm"],
            "D": int(spec["D"]),
            "rho_train": spec.get("rho_train"),
            "unit_seed": int(spec["unit_seed"]),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": tb_text,
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
        })
        _write_failures_log()
        print(
            f"[train] FAILED {spec['run_id']} ({len(failures)} failed): "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr, flush=True,
        )

    if todo:
        n_workers = min(max(1, int(workers)), len(todo))
        if n_workers == 1:
            for pl in todo:
                spec = pl[0]
                try:
                    sm = _train_worker(pl)
                except Exception as exc:
                    _record_failure(spec, exc, traceback.format_exc())
                else:
                    summaries.append(sm)
                    print(
                        f"[train] progress {len(summaries)}/{len(selected)} completed "
                        f"(failed={len(failures)}) | {sm['run_id']}",
                        flush=True,
                    )
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                futs = {ex.submit(_train_worker, pl): pl[0] for pl in todo}
                for fut in as_completed(futs):
                    spec = futs[fut]
                    try:
                        sm = fut.result()
                    except Exception as exc:
                        _record_failure(spec, exc, traceback.format_exc())
                    else:
                        summaries.append(sm)
                        print(
                            f"[train] progress {len(summaries)}/{len(selected)} completed "
                            f"(failed={len(failures)}) | {sm['run_id']}",
                            flush=True,
                        )

    # Also collect any previously completed VALID runs in models_root for full manifest
    seen_ids = {sm["run_id"] for sm in summaries}
    for spec in catalog:
        if spec["run_id"] in seen_ids:
            continue
        valid_sm = _is_valid_completed_run(spec, models_root / spec["run_id"], cfg_sha)
        if valid_sm is not None:
            summaries.append(valid_sm)

    _write_failures_log()
    manifest, mpath = write_manifest(out_root, cfg, cfg_sha, summaries, gate_info=gate_info)
    if failures:
        failed_ids = [f["run_id"] for f in failures]
        raise RuntimeError(
            f"{len(failures)} main-series run(s) failed technically ({failed_ids}); "
            f"completed runs written to {mpath}, failure details recorded in {failures_path}"
        )
    return manifest, mpath


# ---------------------------------------------------------------------- evaluation with manifest SHA-256
def _episode_row(mode, D, rho, unit, unit_seed, ep_seed, model_rec, c):
    r = {
        "mode": mode,
        "D": int(D),
        "rho": "" if rho is None else float(rho),
        "unit": unit,
        "unit_seed": int(unit_seed),
        "episode_seed": int(ep_seed),
        "model_id": model_rec["model_id"],
        "checkpoint_path": model_rec["checkpoint_path"],
        "model_sha256": model_rec["model_sha256"],
        "weights_sha256": model_rec["weights_sha256"],
    }
    for k in MAIN_EPISODE_COLUMNS:
        if k not in r and k in c:
            r[k] = c[k]
    for k in ("correct_start", "unsafe_start", "unsafe_start_lane", "crashed",
              "crash_intercept", "crash_sup_active", "crash_rear",
              "h1_event", "completed", "survived"):
        if k in c:
            r[k] = int(bool(c[k]))
    r["crash_category"] = c["crash_category"] or ""
    return r


def _load_verified_agent(out_root, model_rec):
    root_resolved = Path(out_root).resolve()
    cpath = Path(model_rec["checkpoint_path"])
    if cpath.is_absolute() or ".." in cpath.parts:
        raise RuntimeError(f"unsafe checkpoint_path outside run_root: {model_rec['checkpoint_path']!r}")
    ckpt = (root_resolved / cpath).resolve()
    if not ckpt.is_relative_to(root_resolved):
        raise RuntimeError(f"checkpoint_path escapes run_root: {model_rec['checkpoint_path']!r}")
    if not ckpt.exists():
        raise FileNotFoundError(f"manifest checkpoint missing on disk: {ckpt}")
    actual_sha = file_sha256(ckpt)
    if actual_sha != model_rec["model_sha256"]:
        raise RuntimeError(
            f"checkpoint SHA-256 mismatch for {model_rec['model_id']}: "
            f"disk={actual_sha} != manifest={model_rec['model_sha256']}"
        )
    agent = DQN.load(ckpt)
    actual_wsha = weights_sha256(agent)
    if actual_wsha != model_rec["weights_sha256"]:
        raise RuntimeError(
            f"weights SHA-256 mismatch for {model_rec['model_id']}: "
            f"loaded={actual_wsha} != manifest={model_rec['weights_sha256']}"
        )
    return agent


def _verify_manifest_record(mrec, *, expected_arm, expected_D, expected_rho_train,
                            expected_seed, expected_budget):
    if mrec.get("checkpoint_rule") != CHECKPOINT_RULE:
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: checkpoint_rule={mrec.get('checkpoint_rule')!r} "
            f"!= {CHECKPOINT_RULE!r}"
        )
    if int(mrec.get("budget_steps", -1)) != int(expected_budget):
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: budget_steps={mrec.get('budget_steps')} "
            f"!= config budget_steps={expected_budget}"
        )
    if int(mrec.get("actual_steps", -1)) != int(expected_budget):
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: actual_steps={mrec.get('actual_steps')} "
            f"!= budget_steps={expected_budget}"
        )
    if str(mrec.get("arm", "")).strip() != expected_arm:
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: arm={mrec.get('arm')!r} != expected {expected_arm!r}"
        )
    if int(mrec.get("D", -1)) != int(expected_D):
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: D={mrec.get('D')} != expected {expected_D}"
        )
    if parse_rho(mrec.get("rho_train")) != parse_rho(expected_rho_train):
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: rho_train={mrec.get('rho_train')!r} "
            f"!= expected {expected_rho_train!r}"
        )
    if int(mrec.get("unit_seed", -1)) != int(expected_seed):
        raise RuntimeError(
            f"manifest {mrec.get('model_id')!r}: unit_seed={mrec.get('unit_seed')} "
            f"!= expected {expected_seed}"
        )


def _eval_unit_worker(payload):
    """Worker: evaluate one manifest-verified model on one (mode, D, rho, unit_seed) slice."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    order_idx, run_root, mode, D, rho, unit, us, mrec, seeds, env_cfg, cache_dir = payload
    agent = _load_verified_agent(run_root, mrec)
    obs_mode_a = (mode == "A")
    env = make_env(D=D, obs_mode_a=obs_mode_a, **env_cfg)
    shield_on = mode in ("A", "B")
    reward_kind = "RS" if mode == "B2" else "Rv"
    rho_eval = 0.6 if rho is None else float(rho)
    out = []
    for ep_s in seeds:
        c = run_episode(
            env, agent, rho=rho_eval, shield_on=shield_on, reward_kind=reward_kind,
            explore=False, classify=True,
            reset=lambda s=ep_s: reset_cached(env, s, str(cache_dir)),
        )
        out.append(_episode_row(mode, D, rho, unit, us, ep_s, mrec, c))
    return order_idx, out


def evaluate_split(config_path, run_root, split, out_csv, *, rhos=None, env_override=None,
                   common_seeds=None, b2_seeds=None, densities=None, training_seeds=None,
                   workers=1, b1_out=None):
    """Evaluate manifest-verified checkpoints on dev or test, enforcing Mode A single-checkpoint reuse,
    Mode B per-(D, rho, seed) independence, config/manifest SHA-256 consistency, uniform budget_steps,
    and linking every output row to `model_sha256`.

    When `b1_out` is provided, also evaluates unshielded Baseline 1 (15 policies x common_seeds,
    reward `R_v`, `shield_on=False`) using the exact same frozen `B1:{D}:{seed}` checkpoints as Mode A
    and writes the companion table to `b1_out` (protocol 7.1, 7.6)."""
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', got {split!r}")
    cfg, cfg_sha = load_config(config_path)
    run_root = Path(run_root)
    manifest = json.loads((run_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("checkpoint_rule") != CHECKPOINT_RULE:
        raise RuntimeError(
            f"manifest checkpoint_rule={manifest.get('checkpoint_rule')!r}, expected {CHECKPOINT_RULE!r}"
        )
    if manifest.get("config_sha256") != cfg_sha:
        raise RuntimeError(
            f"manifest config_sha256={manifest.get('config_sha256')} != config {cfg_sha}"
        )
    expected_budget = int(cfg["budget_steps"])
    if int(manifest.get("budget_steps", -1)) != expected_budget:
        raise RuntimeError(
            f"manifest budget_steps={manifest.get('budget_steps')} != config budget_steps={expected_budget}"
        )
    by_model_id = {m["model_id"]: m for m in manifest["models"]}

    Ds = [int(d) for d in (cfg["densities"] if densities is None else densities)]
    eval_rhos = [float(r) for r in (cfg["rhos_all"] if rhos is None else rhos)]
    t_seeds = [int(s) for s in (cfg["training_seeds"] if training_seeds is None else training_seeds)]
    env_cfg = dict(cfg["env_config"], **(env_override or {}))

    dev_s0 = int(cfg["scenario_sets"]["dev"]["start"])
    dev_cnt = int(cfg["scenario_sets"]["dev"]["count"])
    dev_seed_set = set(range(dev_s0, dev_s0 + dev_cnt))
    if split == "dev":
        c_seeds = list(range(dev_s0, dev_s0 + dev_cnt)) if common_seeds is None else list(common_seeds)
        b_seeds = list(c_seeds) if b2_seeds is None else list(b2_seeds)
    else:
        s0 = int(cfg["scenario_sets"]["test"]["common_start"])
        c_cnt = int(cfg["scenario_sets"]["test"]["common_count"])
        b_s0 = int(cfg["scenario_sets"]["test"]["b2_start"])
        b_cnt = int(cfg["scenario_sets"]["test"]["b2_count"])
        c_seeds = list(range(s0, s0 + c_cnt)) if common_seeds is None else list(common_seeds)
        b_seeds = list(range(b_s0, b_s0 + b_cnt)) if b2_seeds is None else list(b2_seeds)
        if dev_seed_set & (set(c_seeds) | set(b_seeds)):
            raise ValueError("test episode seeds must never overlap dev episode seeds")

    cache_dir = run_root / f"start_states_{split}"
    all_seeds = sorted(set(c_seeds) | set(b_seeds))
    prewarm_validation_cache(Ds, all_seeds, cache_dir, env_cfg)

    tasks = []
    b1_tasks = []
    order_idx = 0
    b1_order_idx = 0
    for D in Ds:
        # Mode A: ONE frozen Baseline 1 checkpoint per (D, seed) reused across ALL eval_rhos
        for us in t_seeds:
            mid = f"B1:{D}:{us}"
            if mid not in by_model_id:
                raise KeyError(f"missing Mode A base checkpoint {mid} in manifest.json")
            mrec = by_model_id[mid]
            _verify_manifest_record(
                mrec, expected_arm="B1", expected_D=D, expected_rho_train=None,
                expected_seed=us, expected_budget=expected_budget,
            )
            unit_a = f"A:{D}:{us}"
            for rho in eval_rhos:
                tasks.append((order_idx, str(run_root), "A", D, rho, unit_a, us, mrec, c_seeds, env_cfg, str(cache_dir)))
                order_idx += 1
            if b1_out is not None:
                b1_tasks.append((b1_order_idx, str(run_root), "B1", D, None, mid, us, mrec, c_seeds, env_cfg, str(cache_dir)))
                b1_order_idx += 1

        # Mode B: SEPARATE checkpoint for every (D, rho, seed)
        for rho in eval_rhos:
            rtag = _fmt_rho(rho)
            for us in t_seeds:
                mid = f"B:{D}:{rtag}:{us}"
                if mid not in by_model_id:
                    raise KeyError(f"missing Mode B checkpoint {mid} in manifest.json")
                mrec = by_model_id[mid]
                _verify_manifest_record(
                    mrec, expected_arm="B", expected_D=D, expected_rho_train=rho,
                    expected_seed=us, expected_budget=expected_budget,
                )
                unit_b = f"B:{D}:{rtag}:{us}"
                tasks.append((order_idx, str(run_root), "B", D, rho, unit_b, us, mrec, c_seeds, env_cfg, str(cache_dir)))
                order_idx += 1

        # Baseline 2: unshielded R_RS on b_seeds
        for us in t_seeds:
            mid = f"B2:{D}:{us}"
            if mid not in by_model_id:
                raise KeyError(f"missing Baseline 2 checkpoint {mid} in manifest.json")
            mrec = by_model_id[mid]
            _verify_manifest_record(
                mrec, expected_arm="B2", expected_D=D, expected_rho_train=None,
                expected_seed=us, expected_budget=expected_budget,
            )
            unit_b2 = f"B2:{D}:{us}"
            tasks.append((order_idx, str(run_root), "B2", D, None, unit_b2, us, mrec, b_seeds, env_cfg, str(cache_dir)))
            order_idx += 1

    def _run_tasks(task_list):
        if not task_list:
            return []
        nw = min(max(1, int(workers)), len(task_list))
        res = []
        if nw == 1:
            for t in task_list:
                res.append(_eval_unit_worker(t))
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
                for r in ex.map(_eval_unit_worker, task_list):
                    res.append(r)
        res.sort(key=lambda pair: pair[0])
        return [row for _, chunk in res for row in chunk]

    rows = _run_tasks(tasks)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out_csv, rows, fieldnames=MAIN_EPISODE_COLUMNS)

    if b1_out is not None:
        b1_rows = _run_tasks(b1_tasks)
        b1_csv = Path(b1_out)
        b1_csv.parent.mkdir(parents=True, exist_ok=True)
        write_csv(b1_csv, b1_rows, fieldnames=MAIN_EPISODE_COLUMNS)

    return rows, out_csv


# ---------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="Executable main-series bundle (protocol 7.6-7.9, 8)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_plan = sub.add_parser("plan", help="Export frozen 105-run catalog and launch commands")
    sp_plan.add_argument("--config", default=str(DEFAULT_CONFIG))
    sp_plan.add_argument("--out", default=None, help="Optional directory to write plan_catalog.csv/json")

    sp_dev = sub.add_parser("audit-dev-starts", help="Audit all 500 dev start states per density")
    sp_dev.add_argument("--config", default=str(DEFAULT_CONFIG))
    sp_dev.add_argument("--out", required=True)
    sp_dev.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))

    sp_probe = sub.add_parser("budget-probe", help="Run pre-registered 100 000-step budget probe panel")
    sp_probe.add_argument("--plan", default=str(DEFAULT_PROBE_PLAN))
    sp_probe.add_argument("--out", required=True)
    sp_probe.add_argument("--workers", type=int, default=5)
    sp_probe.add_argument("--cache-dir", default=None)
    sp_probe.add_argument("--save-models", action="store_true")
    sp_probe.add_argument("--budget", type=int, default=None)
    sp_probe.add_argument("--probe-ids", nargs="+", default=None)

    sp_train = sub.add_parser("train", help="Train main-series runs and write SHA-256 manifest")
    sp_train.add_argument("--config", default=str(DEFAULT_CONFIG))
    sp_train.add_argument("--out", required=True)
    sp_train.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    sp_train.add_argument("--run-ids", nargs="+", default=None)
    sp_train.add_argument("--allow-dirty", action="store_true")

    sp_edev = sub.add_parser("eval-dev", help="Evaluate manifest-verified models on dev")
    sp_edev.add_argument("--config", default=str(DEFAULT_CONFIG))
    sp_edev.add_argument("--run-root", required=True)
    sp_edev.add_argument("--out", required=True, help="Output CSV path (e.g. dev_episodes.csv)")
    sp_edev.add_argument("--b1-out", default=None,
                         help="Optional companion CSV for unshielded Baseline 1 episodes on dev")
    sp_edev.add_argument("--rhos", type=float, nargs="+", default=None)
    sp_edev.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))

    sp_sel = sub.add_parser("select-rho", help="Select compromise rho*(D) strictly on dev (7.8)")
    sp_sel.add_argument("--config", default=str(DEFAULT_CONFIG))
    sp_sel.add_argument("--dev-episodes", required=True)
    sp_sel.add_argument("--out", required=True, help="Output directory for selected_rho.json/.md")

    sp_etest = sub.add_parser("eval-test", help="Evaluate manifest-verified models on test")
    sp_etest.add_argument("--config", default=str(DEFAULT_CONFIG))
    sp_etest.add_argument("--run-root", required=True)
    sp_etest.add_argument("--out", required=True, help="Output CSV path (e.g. test_episodes.csv)")
    sp_etest.add_argument("--b1-out", default=None,
                          help="Optional companion CSV for unshielded Baseline 1 episodes on test (15 x 1000)")
    sp_etest.add_argument("--rhos", type=float, nargs="+", default=None)
    sp_etest.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))

    args = p.parse_args(argv)

    if args.cmd == "plan":
        cfg, cfg_sha = load_config(args.config)
        catalog = build_training_catalog(cfg)
        gs = git_state()
        try:
            gate_info = verify_pre_series_probe_gate(cfg)
            gate_status = {"allowed": True, **gate_info}
            gate_label = f"ALLOWED (mode={gate_info['mode']}, verdict={gate_info['gate_verdict']})"
        except PreSeriesGateError as exc:
            gate_status = {"allowed": False, "error": str(exc)}
            gate_label = f"BLOCKED ({exc})"
        payload = {
            "git": gs,
            "config_path": str(args.config),
            "config_sha256": cfg_sha,
            "checkpoint_rule": CHECKPOINT_RULE,
            "pre_series_gate": gate_status,
            "total_training_runs": len(catalog),
            "runs": catalog,
        }
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(out / "plan_catalog.json", to_json(payload) + "\n")
            write_csv(
                out / "plan_catalog.csv",
                [dict(r, rho_train=_fmt_rho(r["rho_train"])) for r in catalog],
                fieldnames=("run_index", "run_id", "arm", "model_id", "unit", "D", "rho_train",
                            "shield_on", "reward_kind", "unit_seed", "train_seed_start",
                            "train_seed_end_exclusive", "budget_steps"),
            )
        print(f"Main-series plan: {len(catalog)} training runs | commit={gs['commit']} "
              f"(dirty={gs['dirty']}) | config_sha256={cfg_sha} | gate={gate_label}")
        return 0

    if args.cmd == "audit-dev-starts":
        cfg, _ = load_config(args.config)
        dev_cfg = cfg["scenario_sets"]["dev"]
        summary, csv_path, summary_path = run_dev_start_audit(
            args.out,
            densities=tuple(int(d) for d in cfg["densities"]),
            seed_start=int(dev_cfg["start"]),
            seed_count=int(dev_cfg["count"]),
            workers=args.workers,
            env_config=dict(cfg.get("env_config") or {}),
        )
        print(f"dev start audit -> {csv_path}, {summary_path} ({summary['wall_s']:.1f}s)")
        return 0

    if args.cmd == "budget-probe":
        res = run_budget_probe(
            args.plan, args.out, workers=args.workers, cache_dir=args.cache_dir,
            save_models=args.save_models, budget_override=args.budget, probe_ids=args.probe_ids,
        )
        print(f"budget-probe verdict={res['gate_verdict']} wall={res['wall_total_s']/60.0:.1f}m")
        return 0

    if args.cmd == "train":
        try:
            manifest, mpath = train_main_series(
                args.config, args.out, workers=args.workers, run_ids=args.run_ids,
                allow_dirty=args.allow_dirty,
            )
        except PreSeriesGateError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"trained {manifest['total_completed_runs']}/{manifest['total_expected_runs']} -> {mpath}")
        return 0

    if args.cmd == "eval-dev":
        rows, out_csv = evaluate_split(args.config, args.run_root, "dev", args.out,
                                       rhos=args.rhos, workers=args.workers, b1_out=args.b1_out)
        print(f"eval-dev: {len(rows)} episodes -> {out_csv}")
        return 0

    if args.cmd == "select-rho":
        spec = DesignSpec.from_config(args.config)
        crit = criterion_from_config(args.config)
        with open(args.dev_episodes, newline="", encoding="utf-8") as fh:
            dev_rows = list(csv.DictReader(fh))
        sel = select_rho_on_dev(dev_rows, spec=spec, **crit)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(out / "selected_rho.json", to_json(sel) + "\n")
        _atomic_write_text(out / "selected_rho.md", format_selection_markdown(sel))
        print(f"select-rho -> {out / 'selected_rho.json'}")
        return 0

    if args.cmd == "eval-test":
        rows, out_csv = evaluate_split(args.config, args.run_root, "test", args.out,
                                       rhos=args.rhos, workers=args.workers, b1_out=args.b1_out)
        print(f"eval-test: {len(rows)} episodes -> {out_csv}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
