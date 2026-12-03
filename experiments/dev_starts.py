"""Audit of dev start states (seeds 20 000..20 499, D in {10, 25, 40}) before opening test.

Start states (warm-up + ego insertion + correct_start at rho_start = 1.0 s) depend exclusively on
(D, episode_seed) and do not depend on trained policies or test outcomes (protocol 6, 7.6).
Running this audit on dev estimates the valid-start fraction p_valid(D) and its conservative
one-sided 95% Clopper-Pearson lower bound so that H1a / H1b power can be recomputed and the
assigned test episode lists fixed before test is ever opened.

    python -m experiments.dev_starts --out runs/dev_start_audit --workers 12
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from analysis.binomial import ALPHA, cp_lower, cp_upper  # noqa: E402
from experiments.env import make_env  # noqa: E402
from experiments.generator import RHOS  # noqa: E402
from experiments.pilot import machine_journal, start_summary, to_json, warmup_check  # noqa: E402

DENSITIES = (10, 25, 40)
DEV_SEED_START = 20_000
DEV_SEED_COUNT = 500
TEST_SEED_MIN = 100_000
TEST_SEED_MAX = 199_999

CSV_COLUMNS = (
    "D", "lane", "x", "v0", "target_speed", "insert_ok", "removed", "n_window",
    "density", "mean_speed", "warmup_10_15", "warmup_15_20", "seed", "t_reset",
    *(f"unsafe_a_{r}" for r in RHOS),
    *(f"unsafe_b_{r}" for r in RHOS),
)


def _audit_chunk(task):
    """Worker: evaluate a batch of seeds for one density D in a single-threaded process."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    D, seeds, env_config = task
    env = make_env(D=int(D), **(env_config or {}))
    out = []
    for s in seeds:
        t0 = time.perf_counter()
        env.reset(seed=int(s))
        t_reset = time.perf_counter() - t0
        info = dict(env.start_info, seed=int(s), t_reset=float(t_reset))
        out.append(info)
    return int(D), out


def flatten_start_info(info):
    row = {k: v for k, v in info.items() if k not in ("unsafe", "unsafe_lane")}
    row.update({f"unsafe_a_{r}": int(info["unsafe"][r]) for r in RHOS})
    row.update({f"unsafe_b_{r}": int(info["unsafe_lane"][r]) for r in RHOS})
    return row


def summarize_dev_starts(infos_by_D, seed_start, seed_count, *, wall_s=None):
    per_D = {}
    for D in sorted(infos_by_D):
        infos = infos_by_D[D]
        n = len(infos)
        n_unsafe = sum(1 for i in infos if i["unsafe_lane"][1.0])
        n_valid = n - n_unsafe
        s = start_summary(D, infos)
        has_warmup = all(i.get("warmup_10_15") is not None and i.get("warmup_15_20") is not None
                         for i in infos)
        w = warmup_check(infos) if has_warmup else None
        per_D[str(D)] = {
            "D": int(D),
            "n": n,
            "n_valid": n_valid,
            "n_unsafe_ego_1_0": n_unsafe,
            "p_valid": float(n_valid / n) if n else None,
            "p_valid_cp_lower_95": float(cp_lower(n_valid, n, ALPHA)) if n else None,
            "p_valid_cp_upper_95": float(cp_upper(n_valid, n, ALPHA)) if n else None,
            "p_unsafe": float(n_unsafe / n) if n else None,
            "p_unsafe_cp_upper_95": float(cp_upper(n_unsafe, n, ALPHA)) if n else None,
            "insert_ok": int(s["ok"]),
            "removed_hist": {"0": s["removed"][0], "1": s["removed"][1], "2": s["removed"][2]},
            "unsafe_a_by_rho": {str(k): int(v) for k, v in s["unsafe_a"].items()},
            "unsafe_b_by_rho": {str(k): int(v) for k, v in s["unsafe_b"].items()},
            "density_start_mean": s["density"],
            "n_window_start_mean": s["n_window"],
            "n_outside_start_mean": s["n_outside_start"],
            "speed_start_mean": s["speed"],
            "t_reset_mean_s": s["t_reset"],
            "warmup_check": w,
        }
    return {
        "split": "dev",
        "seed_start": int(seed_start),
        "seed_end": int(seed_start + seed_count - 1),
        "seed_count_per_D": int(seed_count),
        "densities": [int(d) for d in sorted(infos_by_D)],
        "total_start_states": int(sum(len(v) for v in infos_by_D.values())),
        "wall_s": wall_s,
        "by_density": per_D,
        "journal_machine": machine_journal(),
    }


def run_dev_start_audit(out, *, densities=DENSITIES, seed_start=DEV_SEED_START,
                        seed_count=DEV_SEED_COUNT, workers=1, env_config=None):
    seeds = list(range(int(seed_start), int(seed_start) + int(seed_count)))
    if any(TEST_SEED_MIN <= s <= TEST_SEED_MAX for s in seeds):
        raise ValueError(
            f"dev start-state audit must never touch test seeds ({TEST_SEED_MIN}..{TEST_SEED_MAX})"
        )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    workers = max(1, int(workers))
    tasks = []
    chunk_size = max(1, int(np.ceil(len(seeds) / max(1, workers))))
    for D in densities:
        for i in range(0, len(seeds), chunk_size):
            tasks.append((int(D), seeds[i:i + chunk_size], env_config))

    infos_by_D = {int(D): [] for D in densities}
    if workers == 1 or len(tasks) == 1:
        for task in tasks:
            D, res = _audit_chunk(task)
            infos_by_D[D].extend(res)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for D, res in ex.map(_audit_chunk, tasks):
                infos_by_D[D].extend(res)

    for D in infos_by_D:
        infos_by_D[D].sort(key=lambda r: int(r["seed"]))

    wall_s = time.perf_counter() - t0
    flat_rows = [flatten_start_info(info) for D in densities for info in infos_by_D[int(D)]]
    csv_path = out / "dev_start_states.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(flat_rows)

    summary = summarize_dev_starts(infos_by_D, seed_start, seed_count, wall_s=wall_s)
    summary_path = out / "dev_start_summary.json"
    summary_path.write_text(to_json(summary) + "\n", encoding="utf-8")
    return summary, csv_path, summary_path


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Audit dev start states (20 000..20 499) across D in {10, 25, 40}"
    )
    p.add_argument("--config", default=None,
                   help="optional configs/main_series.json for densities, dev seed range and env_config")
    p.add_argument("--out", required=True)
    p.add_argument("--seed-start", type=int, default=None)
    p.add_argument("--seed-count", type=int, default=None)
    p.add_argument("--densities", type=int, nargs="+", default=None)
    p.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    args = p.parse_args(argv)

    densities = DENSITIES
    seed_start = DEV_SEED_START
    seed_count = DEV_SEED_COUNT
    env_config = None
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        densities = tuple(int(d) for d in cfg["densities"])
        dev_cfg = cfg["scenario_sets"]["dev"]
        seed_start = int(dev_cfg["start"])
        seed_count = int(dev_cfg["count"])
        env_config = dict(cfg.get("env_config") or {})
    if args.densities is not None:
        densities = tuple(int(d) for d in args.densities)
    if args.seed_start is not None:
        seed_start = int(args.seed_start)
    if args.seed_count is not None:
        seed_count = int(args.seed_count)

    summary, csv_path, summary_path = run_dev_start_audit(
        args.out,
        densities=densities,
        seed_start=seed_start,
        seed_count=seed_count,
        workers=args.workers,
        env_config=env_config,
    )
    print(f"dev start audit complete in {summary['wall_s']:.2f}s -> {csv_path}, {summary_path}",
          flush=True)
    for D, info in summary["by_density"].items():
        print(
            f"  D={D}: valid {info['n_valid']}/{info['n']} ({100*info['p_valid']:.2f}%, "
            f"95% CP lower={100*info['p_valid_cp_lower_95']:.2f}%), "
            f"removed={info['removed_hist']}, density={info['density_start_mean']:.2f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
