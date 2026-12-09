"""Runs the statistical plan of protocol 7.9 on a per-episode table (pilot outputs).

    python -m analysis.run --episodes runs/pilot_run/stats/episodes.csv --out runs/pilot_run/stats

Emits every number the plan mentions: H1a / H1b checks with Clopper-Pearson bounds and the IUT
outcome, CR_total of every arm, the descriptive difference Proposed - Baseline 2 with its
two-factor paired cluster-bootstrap interval, the seven primary checks of H2 / H3 (estimate, standard
error, signed root, one-sided bootstrap p, Holm, sensitivity analysis with shared scenario ids,
reconciled outcome), the control model, the contrast of differences, adjacent contrasts, Page's
tests and the dispersion diagnostics. On pilot data the numbers only show that the chain runs;
they are not evidence for or against H1-H3.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from analysis import binomial as B
from analysis import plan as P
from analysis.compromise import (CompromiseSelectionError, criterion_from_config,
                                 evaluate_selected_rho_on_test)
from analysis.design import (DesignCompletenessError, DesignSpec, _file_sha256, normalize_mode,
                             parse_bool, parse_rho, select_descriptive_rows, select_h1_diff_rows,
                             select_h2_rows, select_h3_rows, validate_design_completeness,
                             validate_model_manifest)

SPEC = DesignSpec()
H1_RHOS = SPEC.h1a_rhos           # rho levels of H1a; 0.4 is boundary, 0.1 / 0.2 are descriptive
H23_RHOS = SPEC.h23_rhos          # rho levels of H2 and H3 (rho >= tau_eff)
DESCRIPTIVE_RHOS = SPEC.descriptive_rhos


def read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _rho_str(rho):
    return "" if rho is None else str(rho)


def _rho_role(mode, rho, spec=SPEC):
    if mode == spec.b2_arm:
        return "H1b"
    if rho in set(spec.descriptive_rhos):
        return "descriptive (rho < tau_eff)"
    if rho in set(spec.h1a_rhos):
        return "primary (H1a, H2/H3)"
    if rho in set(spec.h23_rhos):
        return "primary (H2/H3) / H1 boundary"
    return "descriptive"


def h1_checks(rows, spec=SPEC):
    """One check per policy x mode x D x rho (filtered arms) or per policy x D (Baseline 2).
    Includes descriptive rho levels (0.1, 0.2, 0.4 s) alongside H1a levels (0.6, 1.0 s)."""
    groups = {}
    for r in rows:
        mode = normalize_mode(r["mode"])
        D = float(r["D"])
        rho = None if mode == spec.b2_arm else parse_rho(r.get("rho"))
        unit = str(r["unit"]).strip()
        key = (mode, D, rho, unit)
        groups.setdefault(key, []).append(r)
    out = []
    ordered = sorted(groups.items(),
                     key=lambda kv: (kv[0][0], kv[0][1], -1.0 if kv[0][2] is None else kv[0][2], kv[0][3]))
    for (mode, D, rho, unit), ep in ordered:
        valid = [r for r in ep if parse_bool(r["correct_start"], "correct_start")]
        x = sum(parse_bool(r["h1_event"], "h1_event") for r in valid)
        n = len(valid)
        crashes = sum(parse_bool(r["crashed"], "crashed") for r in ep)
        crashes_valid = sum(parse_bool(r["crashed"], "crashed") for r in valid)
        hashes = sorted({str(r["model_sha256"]).strip().lower() for r in ep
                         if r.get("model_sha256") not in (None, "")})
        item = dict(mode=mode, D=D, rho=_rho_str(rho), unit=unit, n=len(ep), n_valid=n, events=x,
                    rho_cls=sorted({str(r["rho_cls"]).strip() for r in ep}),
                    crashes=crashes, CR_total=crashes / len(ep),
                    CR_total_valid=(crashes_valid / n) if n else None,
                    share=(x / n) if n else None, upper=B.cp_upper(x, n) if n else None,
                    lower=B.cp_lower(x, n) if n else None, decision=B.h1_decision(x, n))
        if hashes:
            item["model_sha256"] = hashes[0] if len(hashes) == 1 else "/".join(hashes)
        out.append(item)
    return out


def h1_summary(checks, spec=SPEC):
    arms = set(spec.h1a_arms)
    h1_rhos = {round(float(r), 6) for r in spec.h1a_rhos}
    a = [c for c in checks
         if normalize_mode(c["mode"]) in arms and parse_rho(c.get("rho")) in h1_rhos]
    b = [c for c in checks if normalize_mode(c["mode"]) == spec.b2_arm]
    return dict(H1a=dict(checks=len(a), confirmed=sum(c["decision"] == B.CONFIRMED for c in a),
                         exceeded=sum(c["decision"] == B.EXCEEDED for c in a),
                         outcome="confirmed" if a and all(c["decision"] == B.CONFIRMED for c in a) else "not confirmed"),
                H1b=dict(checks=len(b), exceeded=sum(c["decision"] == B.EXCEEDED for c in b),
                         confirmed=sum(c["decision"] == B.CONFIRMED for c in b),
                         outcome="confirmed" if b and all(c["decision"] == B.EXCEEDED for c in b) else "not confirmed"))


def h1_difference(rows, n_boot, rng, spec=SPEC):
    """CR_ego(Proposed, mode B, rho) - CR_ego(Baseline 2) per D and rho in spec.h1a_rhos on correct
    starts, with the two-way cluster bootstrap that keeps the shared episode_seed.  Baseline 2
    events are the ones classified at the reference rho; extra Baseline 2 scenarios are excluded
    from the pair and reported."""
    diff_rows = select_h1_diff_rows(rows, spec)

    def events(mode, D, rho=None):
        g = {}
        for r in diff_rows:
            if (normalize_mode(r["mode"]) == mode and float(r["D"]) == D
                    and (rho is None or parse_rho(r.get("rho")) == rho)
                    and parse_bool(r["correct_start"], "correct_start")):
                g.setdefault(str(r["unit"]).strip(), {})[int(float(r["episode_seed"]))] = int(
                    parse_bool(r["h1_event"], "h1_event"))
        return g

    out = []
    for D in sorted({float(r["D"]) for r in diff_rows}):
        base = events(spec.b2_arm, D)
        for rho in spec.h1a_rhos:
            prop = events("B", D, round(float(rho), 6))
            if prop and base:
                b = B.bootstrap_h1_diff_twoway(prop, base, n_boot=n_boot,
                                               seed=int(rng.integers(2**31 - 1)))
                out.append(dict(D=D, rho=rho, difference=b["diff"], lower=b["ci_low"],
                                upper=b["ci_high"], policies=(b["n_units_proposed"],
                                                              b["n_units_baseline2"]),
                                n_common_scenarios=b["n_common_scenarios"],
                                n_extra_b2_excluded=b["n_extra_b2_excluded"]))
    return out


def descriptive_cells(rows, spec=SPEC):
    """Descriptive cell summary across every valid arm and rho level present in the table,
    including descriptive rho in {0.1, 0.2} s and boundary rho = 0.4 s."""
    desc_rows = select_descriptive_rows(rows, spec)
    groups = {}
    for r in desc_rows:
        mode = normalize_mode(r["mode"])
        D = float(r["D"])
        rho = None if mode == spec.b2_arm else parse_rho(r.get("rho"))
        groups.setdefault((mode, D, rho), []).append(r)
    ordered = sorted(groups.items(),
                     key=lambda kv: (kv[0][0], kv[0][1], -1.0 if kv[0][2] is None else kv[0][2]))
    out = []
    for (mode, D, rho), ep in ordered:
        units = {str(r["unit"]).strip() for r in ep}
        valid = [r for r in ep if parse_bool(r["correct_start"], "correct_start")]
        n_ep, n_valid = len(ep), len(valid)
        crashes = sum(parse_bool(r["crashed"], "crashed") for r in ep)
        h1_events = sum(parse_bool(r["h1_event"], "h1_event") for r in valid)
        e_sum = float(sum(float(r["E"]) for r in ep))
        n_exec_sum = float(sum(float(r["N_exec"]) for r in ep))
        n_blocked_sum = float(sum(float(r["N_blocked"]) for r in ep))
        n_att_sum = float(sum(float(r["N_att"]) for r in ep))
        out.append(dict(
            mode=mode, D=D, rho=_rho_str(rho), role=_rho_role(mode, rho, spec),
            n_units=len(units), n_episodes=n_ep, n_valid=n_valid,
            CR_total=(crashes / n_ep) if n_ep else None,
            CR_ego_op=(h1_events / n_valid) if n_valid else None,
            v_eff=float(np.mean([float(r["v_eff"]) for r in ep])) if ep else None,
            N_exec_rate=(n_exec_sum / e_sum) if e_sum > 0 else None,
            N_blocked_rate=(n_blocked_sum / e_sum) if e_sum > 0 else None,
            N_att_rate=(n_att_sum / e_sum) if e_sum > 0 else None,
            BLCR=(n_blocked_sum / n_att_sum) if n_att_sum > 0 else None,
        ))
    return out


def fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return "nan" if np.isnan(x) else f"{x:.{nd}f}"
    return str(x)


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows])


def main(argv=None):
    p = argparse.ArgumentParser(description="Statistical plan of protocol 7.9 and compromise check 7.8")
    p.add_argument("--episodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=None, help="optional configs/main_series.json for DesignSpec")
    p.add_argument("--manifest", default=None, help="optional manifest.json verifying model_sha256 bindings")
    p.add_argument("--run-root", default=None, help="root directory of checkpoints for --verify-checkpoints")
    p.add_argument("--verify-checkpoints", action="store_true",
                   help="re-hash referenced .npz checkpoints on disk against --manifest")
    p.add_argument("--selected-rho", default=None,
                   help="frozen dev selected_rho.json for out-of-sample test compromise evaluation (7.8)")
    p.add_argument("--boot", type=int, default=1000, help="parametric bootstrap replicates (plan: >= 1000)")
    p.add_argument("--boot-sens", type=int, default=2000, help="two-way cluster bootstrap replicates")
    p.add_argument("--boot-diff", type=int, default=10000, help="paired bootstrap of the H1 difference")
    p.add_argument("--seed", type=int, default=20261110)
    p.add_argument("--design", choices=("main", "pilot"), default="main",
                   help="main: enforce the full pre-registered design before IUT/models; "
                        "pilot: diagnostic run, completeness check skipped")
    args = p.parse_args(argv)
    rows = read(args.episodes)
    cfg_sha = None
    cfg_budget = None
    cfg_dev_range = None
    if args.config:
        spec = DesignSpec.from_config(args.config)
        cfg_sha = _file_sha256(args.config)
        cfg_obj = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if cfg_obj.get("budget_steps") is not None:
            cfg_budget = int(cfg_obj["budget_steps"])
        cfg_dev_range = criterion_from_config(args.config)["dev_seed_range"]
    else:
        spec = SPEC
    if args.design == "main":
        try:
            validate_design_completeness(rows, spec)
        except DesignCompletenessError as exc:
            sys.stderr.write(f"design completeness error: {exc}\n")
            return 2

    manifest_summary = None
    if args.manifest:
        try:
            manifest_obj = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            m_spec = spec if args.design == "main" else DesignSpec(
                densities=spec.densities, h1a_rhos=spec.h1a_rhos, h23_rhos=spec.h23_rhos,
                descriptive_rhos=spec.descriptive_rhos, n_units=None,
                common_scenarios=spec.common_scenarios, b2_scenarios=spec.b2_scenarios,
            )
            run_root = args.run_root or str(Path(args.manifest).resolve().parent)
            manifest_summary = validate_model_manifest(
                rows, manifest_obj, m_spec, run_root=run_root,
                verify_files=bool(args.verify_checkpoints),
                expected_config_sha256=cfg_sha,
                expected_budget_steps=cfg_budget,
                require_complete_manifest=(args.design == "main"),
            )
        except (DesignCompletenessError, OSError, ValueError) as exc:
            sys.stderr.write(f"manifest validation error: {exc}\n")
            return 2

    compromise_eval = None
    if args.selected_rho:
        try:
            sel_obj = json.loads(Path(args.selected_rho).read_text(encoding="utf-8"))
            kw = dict(spec=spec, expected_units=spec.n_units if args.design == "main" else None)
            if cfg_dev_range is not None:
                kw["dev_seed_range"] = cfg_dev_range
            compromise_eval = evaluate_selected_rho_on_test(rows, sel_obj, **kw)
        except (CompromiseSelectionError, OSError, ValueError) as exc:
            sys.stderr.write(f"compromise evaluation error: {exc}\n")
            return 2

    desc_rows = select_descriptive_rows(rows, spec)
    h2_rows = select_h2_rows(rows, spec)
    h3_rows = select_h3_rows(rows, spec)
    rng = np.random.default_rng(args.seed)
    R = dict(args=vars(args), n_rows=len(rows), design=args.design,
             manifest_verification=manifest_summary, compromise_evaluation=compromise_eval)

    checks = h1_checks(desc_rows, spec)
    R["h1_checks"], R["h1"] = checks, h1_summary(checks, spec)
    R["h1_difference"] = h1_difference(rows, args.boot_diff, rng, spec)
    R["descriptive"] = descriptive_cells(desc_rows, spec)

    R["excluded"] = dict(E0=sum(float(r["E"]) <= 0 for r in h3_rows),
                         N_att0=sum(float(r["N_att"]) <= 0 for r in h3_rows),
                         episodes=len(h3_rows))
    R["primary"] = P.run_primary(h3_rows, args.boot, args.boot_sens, args.seed)
    R["control"] = P.CONTROL.function(h3_rows, args.boot, np.random.default_rng([args.seed, 50]))
    R["dispersion"] = dict(N_exec=P.dispersion(h2_rows, "N_exec", P.H2_TERMS, "B"),
                           N_blocked=P.dispersion(h3_rows, "N_blocked", P.H3_TERMS, "AB"),
                           N_att=P.dispersion(h3_rows, "N_att", P.H3_TERMS, "AB"),
                           blocked_share=P.dispersion(h3_rows, "N_blocked", P.H3_TERMS, "AB", trials="N_att"))
    means, reps = P.bootstrap_cells(h2_rows, "v_eff", args.boot_sens, np.random.default_rng([args.seed, 60]))
    con = P.contrast_of_differences(means)
    lo, hi = P.interval([P.contrast_of_differences(m) for m in reps])
    R["contrast"] = dict(estimate=con, lower=lo, upper=hi)
    R["adjacent"], R["page"] = {}, {}
    for outcome in ("v_eff", "N_exec"):
        m0, rp = (means, reps) if outcome == "v_eff" else P.bootstrap_cells(
            h2_rows, outcome, args.boot_sens, np.random.default_rng([args.seed, 61]))
        adj = P.adjacent_contrasts(m0)
        R["adjacent"][outcome] = {k: dict(estimate=v, interval=P.interval([P.adjacent_contrasts(m)[k] for m in rp]))
                                  for k, v in adj.items()}
        for over in ("rho", "D"):
            levels, tab = P.trend_table(h2_rows, outcome, over)
            if tab.size:
                L, pv, how = P.page_test(tab)
                R["page"][f"{outcome} over {over}"] = dict(levels=levels, blocks=len(tab), L=L, p=pv, method=how)

    title = ("# Statistical plan (protocol 7.9) and compromise check (7.8)" if args.design == "main"
             else "# Statistical plan on pilot data (protocol 7.9)")
    intro = (f"Input: `{args.episodes}`, {len(rows)} episodes. Parametric bootstrap: {args.boot} "
             f"replicates; two-way cluster bootstrap: {args.boot_sens}; H1 difference: {args.boot_diff}.")
    if args.design != "main":
        intro += (" Pilot policies are not trained: the numbers show that every step of the plan is "
                  "computed, not that H1-H3 hold.")
    L = [title, "",
         f"Design mode: **{args.design}**"
         + ("" if args.design == "main" else
            " (diagnostic: the pre-registered design completeness is not enforced)") + ".", "",
         intro, ""]
    if manifest_summary is not None:
        gate_line = []
        gs = manifest_summary.get("pre_series_gate")
        if isinstance(gs, dict):
            gsha = gs.get("probe_summary_sha256") or ""
            gate_line = [
                f"Pre-series gate verified: mode=`{gs.get('mode')}`, "
                f"probe_verdict=`{gs.get('gate_verdict')}`, "
                f"convergence_claim={gs.get('convergence_claim')}, "
                f"terminal_stability_verified={gs.get('terminal_stability_verified')}, "
                f"probe_summary_sha256=`{gsha[:12]}`.", "",
            ]
        L += [
            f"Model manifest verified (`{args.manifest}`): checkpoint_rule=`{manifest_summary['checkpoint_rule']}`, "
            f"budget_steps={manifest_summary.get('budget_steps')}, "
            f"units={manifest_summary['n_units_verified']} "
            f"(Mode A unique hashes={manifest_summary['mode_a_unique_hashes']} reused across rho; "
            f"Mode B unique hashes={manifest_summary['mode_b_unique_hashes']}; "
            f"B2 unique hashes={manifest_summary['b2_unique_hashes']}), "
            f"files re-hashed on disk={manifest_summary['files_verified']} "
            f"(npz tensor weights verified={manifest_summary.get('weights_verified', 0)}), "
            f"config_sha256=`{manifest_summary.get('config_sha256')}`, "
            f"git_commit=`{manifest_summary.get('git_commit')}`.", "",
            *gate_line,
            "### Trained unit to model hash binding (manifest)", "",
            table(
                ["unit", "mode", "arm", "D", "rho_train", "unit_seed", "model_id",
                 "checkpoint_path", "model_sha256", "weights_sha256"],
                [[b["unit"], b["mode"], b["arm"], b["D"],
                  "—" if b["rho_train"] is None else f"{b['rho_train']:g}",
                  b["unit_seed"], b["model_id"], b["checkpoint_path"],
                  f"`{b['model_sha256']}`",
                  f"`{b['weights_sha256']}`" if b["weights_sha256"] else "—"]
                 for b in manifest_summary.get("unit_bindings", [])],
            ), "",
        ]
    has_h1_hashes = any("model_sha256" in c for c in checks)
    h1_header = ["arm", "D", "rho", "unit", "n", "n_valid", "CR_total", "events CR_ego_op",
                 "rho_cls", "upper 95 %", "lower 95 %", "decision"]
    if has_h1_hashes:
        h1_header.insert(4, "model_sha256")
    h1_rows = []
    for c in checks:
        row_vals = [c["mode"], c["D"], c["rho"] or "—", c["unit"], c["n"], c["n_valid"],
                    c["CR_total"], c["events"], "/".join(c["rho_cls"]), c["upper"], c["lower"],
                    c["decision"]]
        if has_h1_hashes:
            h1_sha = c.get("model_sha256", "")
            row_vals.insert(4, f"`{h1_sha[:12]}`" if h1_sha else "—")
        h1_rows.append(row_vals)
    L += [
         "## Part I. Confirmatory hypothesis checks (H1–H3), control M5 and secondary analyses", "",
         "## H1: checks on episodes with a correct start", "",
         "Start rule and classification rho: `experiments/h1.py` (correct start at rho = 1.0 s for every arm; "
         "Baseline 2 classified at the reference rho = 1.0 s). `rho_cls` is the rho used for the categories.", "",
         table(h1_header, h1_rows), "",
         f"H1a (IUT over the {R['h1']['H1a']['checks']} checks with rho in {{0.6; 1.0}}): **{R['h1']['H1a']['outcome']}** "
         f"({R['h1']['H1a']['confirmed']} confirmed, {R['h1']['H1a']['exceeded']} exceeded). "
         f"H1b (IUT over the {R['h1']['H1b']['checks']} Baseline 2 checks): **{R['h1']['H1b']['outcome']}** "
         f"({R['h1']['H1b']['exceeded']} exceeded, {R['h1']['H1b']['confirmed']} confirmed). "
         "Checks with rho = 0.4 are the boundary level and checks with rho in {0.1; 0.2} violate rho >= tau_eff: "
         "both are descriptive and outside the H1a decision.", "",
         "Descriptive difference CR_ego_op(Proposed, mode B) − CR_ego_op(Baseline 2) on the common "
         "correct-start scenarios, two-factor cluster bootstrap (shared scenario multiplicities):", "",
         table(["D", "rho", "difference", "lower 95 %", "upper 95 %", "common scenarios",
                "extra B2 excluded", "policies (Proposed, Baseline 2)"],
               [[d["D"], d["rho"], d["difference"], d["lower"], d["upper"], d["n_common_scenarios"],
                 d["n_extra_b2_excluded"], f"{d['policies'][0]}, {d['policies'][1]}"]
                for d in R["h1_difference"]]), "",
         "## Descriptive cell summary (all rho levels)", "",
         "All present arms and rho levels (including descriptive rho in {0.1; 0.2} s and boundary rho = 0.4 s). "
         "Descriptive levels rho in {0.1; 0.2} s are reported here and in the H1 table above, and excluded from "
         "primary H1a IUT, H2/H3 models, control M5, sensitivity, dispersion, contrasts and Page's test.", "",
         table(["arm", "D", "rho", "role", "units", "episodes", "n_valid", "CR_total", "CR_ego_op",
                "v_eff", "N_exec/E", "N_blocked/E", "N_att/E", "BLCR"],
               [[d["mode"], d["D"], d["rho"] or "—", d["role"], d["n_units"], d["n_episodes"], d["n_valid"],
                 d["CR_total"], d["CR_ego_op"], d["v_eff"], d["N_exec_rate"], d["N_blocked_rate"],
                 d["N_att_rate"], d["BLCR"]] for d in R["descriptive"]]), "",
         "## H2 / H3: seven primary checks", "",
         "Selected rows: rho in {0.4; 0.6; 1.0} s (mode B for H2, modes A and B for H3 and M5; descriptive "
         "rho in {0.1; 0.2} s excluded). Covariates: Dc = (D − 25) / 10, rhoc = rho − 2/3 (grid means), "
         "mode = 1 for mode B. One-sided p: parametric bootstrap of the signed likelihood root under the null "
         "model; Holm over the seven checks in each analysis; sensitivity: two-way cluster bootstrap that keeps "
         "shared scenario ids.", "",
         table(["check", "function", "model", "estimate", "SE", "signed root", "p (bootstrap)",
                "B / B_conv", "stationary share", "p Holm", "converged (via)", "sens. estimate", "sens. 95 % interval",
                "sens. p", "sens. p Holm", "outcome"],
               [[r["check"], f"`{r['function']}`", r["model"], r["primary"]["estimate"], r["primary"]["se"],
                 r["primary"]["root"], r["primary"]["p_boot"],
                 f"{r['primary'].get('B')} / {r['primary'].get('B_conv')}",
                 fmt(r["primary"].get("stationary_share"), 3), r["p_holm_primary"],
                 ("yes" if r["primary"]["converged"] else "no: " + r["primary"]["message"])
                 + f" ({r['primary'].get('converged_via', '')})",
                 r["sensitivity"]["estimate"], f"[{fmt(r['sensitivity']['lower'])}; {fmt(r['sensitivity']['upper'])}]",
                 r["sensitivity"]["p"], r["p_holm_sensitivity"], r["outcome"]] for r in R["primary"]]), "",
         f"Control (outside the family) `{P.CONTROL.function.__name__}`, M5: estimate {fmt(R['control']['estimate'])}, "
         f"SE {fmt(R['control']['se'])}, one-sided bootstrap p {fmt(R['control']['p_boot'])}, "
         f"B/B_conv {R['control'].get('B')}/{R['control'].get('B_conv')}, "
         f"converged: {R['control']['converged']} ({R['control'].get('converged_via', '')}), "
         f"stationary share {fmt(R['control'].get('stationary_share'), 3)}"
         f"{'' if R['control']['converged'] else ' (' + R['control']['message'] + ')'}.", "",
         f"Excluded episodes: E = 0: {R['excluded']['E0']}; N_att = 0 (only from M4): {R['excluded']['N_att0']} of "
         f"{R['excluded']['episodes']}.", "",
         "Pearson dispersion without random effect and overdispersion (Poisson / binomial): "
         + ", ".join(f"{k} {fmt(v, 2)}" for k, v in R["dispersion"].items()) + ".", "",
         "## Descriptive contrasts and monotonicity (secondary)", "",
         f"Contrast of differences [v_eff(40, 1.0) − v_eff(40, 0.4)] − [v_eff(10, 1.0) − v_eff(10, 0.4)]: "
         f"{fmt(con)} [{fmt(lo)}; {fmt(hi)}] m/s.", "",
         table(["outcome", "adjacent levels", "difference", "95 % interval"],
               [[o, k, v["estimate"], f"[{fmt(v['interval'][0])}; {fmt(v['interval'][1])}]"]
                for o, d in R["adjacent"].items() for k, v in d.items()]), "",
         table(["Page's test (decreasing)", "levels", "blocks", "L", "p", "method"],
               [[k, "/".join(f"{x:g}" for x in v["levels"]), v["blocks"], v["L"], v["p"], v["method"]]
                for k, v in R["page"].items()]), "",
         "## Part II. Out-of-sample evaluation of dev-selected compromise rho*(D) (protocol 7.8)", "",
         "Strictly separated from confirmatory H1–H3 hypothesis testing above. Parameter rho*(D) is "
         "selected ONLY on dev (20 000–20 499) and is NEVER re-selected on test. If no admissible "
         "candidate existed on dev for a density D, no substitute is assigned on test.", ""]
    if compromise_eval is None:
        L += ["Dev selection file (`--selected-rho`) was not provided in this invocation.", ""]
    else:
        c_rows = []
        for d_key, e in sorted(compromise_eval["by_density"].items(), key=lambda kv: int(kv[0])):
            if not e["evaluated"]:
                c_rows.append([d_key, e["dev_status"], "—", "—", "—", "—", "—", "—", "—", "not evaluated"])
            else:
                c_rows.append([
                    d_key, e["dev_status"], f"{e['selected_rho']:g}",
                    e["J_dev"], e["J_test"], e["delta_J"],
                    e["v_eff_test"], e["jerk_rms_test"], e["R_int_test"],
                    f"{e['h1a_confirmed_on_test']}/{e['n_units_test']}",
                ])
        L += [
            table(["D", "dev status", "frozen rho*_dev", "J_dev", "J_test", "dJ (test - dev)",
                   "v_eff_test", "JerkRMS_test", "R_int_test", "test H1a confirmed"], c_rows), "",
        ]
    text = "\n".join(L)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "analysis.md", "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(out_dir / "analysis.json", "w", encoding="utf-8") as fh:
        json.dump(R, fh, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
