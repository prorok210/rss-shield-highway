"""Power statements of H1a / H1b (protocol 7.9), block 7 of the review.

    python -m analysis.power [--starts runs/pilot_run/start_states.csv] [--out power.md]

Design: H1a - 60 checks (5 policies x 2 modes x 3 D x 2 rho), 1000 test episodes each, planned
true risk 1 %; H1b - 15 checks (5 Baseline 2 policies x 3 D), 1500 episodes each, planned risk
5 %. The target power is 0.8 for each hypothesis separately.

What is and is not claimed:
  * the checks of a hypothesis share the test scenarios, so they are not independent. The joint
    power is reported as a lower bound that assumes nothing about the dependence (Boole):
    1 - K (1 - p1);
  * the product p1^K is printed only as a naive approximation for independent checks; it is not
    the joint power under shared scenarios;
  * a requirement that H1a and H1b are confirmed simultaneously is a different condition with its
    own target; it is computed separately (simultaneous_bound) and is not part of the plan;
  * every threshold and power is computed from the number of episodes with a correct start
    (n_valid), never from the nominal budget. PowerInput.validate() fails if the reported count
    contradicts the design.
"""
import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analysis.binomial import (ALPHA, DELTA, boole_lower_bound, confirm_threshold, cp_lower,
                               exceed_threshold, independent_product, power_confirm, power_exceed)

TARGET = 0.8
DENSITIES = (10, 25, 40)
H1A = dict(name="H1a", kind="confirm", n_nominal=1000, risk=0.01, checks_per_D=20,
           label="Proposed, rho in {0.6; 1.0}: 5 policies x 2 modes x 2 rho per D")
H1B = dict(name="H1b", kind="exceed", n_nominal=1500, risk=0.05, checks_per_D=5,
           label="Baseline 2: 5 policies per D")


class DesignError(ValueError):
    """The reported number of correct-start episodes contradicts the design."""


def _spec_densities(spec):
    return tuple(int(d) for d in spec.get("densities", DENSITIES))


@dataclass
class PowerInput:
    """Episodes with a correct start per density for one hypothesis. The start state depends on
    (D, episode_seed) only, so all checks of a density share one n_valid."""
    spec: dict
    n_valid: dict                     # D -> episodes with a correct start
    source: str = "nominal budget"

    def validate(self):
        n_nom = self.spec["n_nominal"]
        densities = _spec_densities(self.spec)
        if set(self.n_valid) != set(densities):
            raise DesignError(f"{self.spec['name']}: n_valid is needed for D = {densities}, got {sorted(self.n_valid)}")
        for D, n in self.n_valid.items():
            if int(n) != n or n < 0:
                raise DesignError(f"{self.spec['name']}, D = {D}: n_valid = {n} is not an episode count")
            if n > n_nom:
                raise DesignError(f"{self.spec['name']}, D = {D}: n_valid = {n} exceeds the "
                                  f"{n_nom} episodes of the design")
        return self


def specs_from_config(config_path):
    """Load synchronized H1a / H1b assigned-episode specs from configs/main_series.json."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    test_cfg = cfg["scenario_sets"]["test"]
    n_common = int(test_cfg["common_count"])
    n_b2 = int(test_cfg["b2_count"])
    if n_b2 < n_common:
        raise DesignError(f"config test.b2_count ({n_b2}) < test.common_count ({n_common})")
    n_units = int(cfg["n_units"])
    n_h1a_rhos = len(cfg["rhos_h1a"])
    densities = tuple(int(d) for d in cfg["densities"])
    h1a = dict(H1A, n_nominal=n_common, checks_per_D=n_units * 2 * n_h1a_rhos, densities=densities)
    h1b = dict(H1B, n_nominal=n_b2, checks_per_D=n_units, densities=densities)
    return h1a, h1b


def check_shared_seeds(h1a, h1b):
    """The common test seeds of H1a are a prefix of the Baseline 2 test seeds of H1b: per density
    the correct starts of H1a are a subset of those of H1b, and H1b cannot add more than
    (n_nominal_h1b - n_nominal_h1a) starts."""
    extra_max = int(h1b.spec["n_nominal"]) - int(h1a.spec["n_nominal"])
    densities = _spec_densities(h1a.spec)
    for D in densities:
        a, b = h1a.n_valid[D], h1b.n_valid[D]
        if a > b or b - a > extra_max:
            raise DesignError(f"D = {D}: n_valid of H1a ({a}) and of H1b ({b}) are inconsistent with "
                              f"shared seeds (first {h1a.spec['n_nominal']} of {h1b.spec['n_nominal']})")


def interval_min_power(spec, p_valid_by_D, n_assigned, *, risk=None, _cache=None):
    """Exact worst-case Boole lower bound over every realized valid-start vector n_valid[D] in
    [floor(n_assigned * p_valid_by_D[D]), n_assigned]. Guards against non-monotonic sawtooth drops
    when exact Clopper-Pearson thresholds increment by 1."""
    densities = _spec_densities(spec)
    cache = {} if _cache is None else _cache
    eff_risk = spec["risk"] if risk is None else risk
    per_D_min = {}
    worst_n = {}
    for D in densities:
        if p_valid_by_D[D] <= 0.0:
            raise DesignError(f"D = {D}: p_valid must be positive, got {p_valid_by_D[D]}")
        lo = int(math.floor(int(n_assigned) * float(p_valid_by_D[D])))
        hi = int(n_assigned)
        best_p = 2.0
        best_n = lo
        for n in range(lo, hi + 1):
            key = (spec["kind"], eff_risk, n)
            p1 = cache.get(key)
            if p1 is None:
                p1 = single_power(spec, n, eff_risk)
                cache[key] = p1
            if p1 < best_p:
                best_p = p1
                best_n = n
        per_D_min[D] = best_p
        worst_n[D] = best_n
    powers = [per_D_min[D] for D in densities for _ in range(spec["checks_per_D"])]
    return boole_lower_bound(powers), worst_n


def required_assigned_count(spec, p_valid_by_D, *, target=TARGET, max_n=20_000,
                            uniform_over_interval=True):
    """Smallest assigned episode count N >= spec['n_nominal'] achieving Boole joint power >= target.
    When `uniform_over_interval=True` (default), guarantees Boole joint power >= target for EVERY
    realized valid-start count in [floor(N * p_valid_by_D[D]), N], avoiding discrete sawtooth traps."""
    densities = _spec_densities(spec)
    for D in densities:
        if p_valid_by_D[D] <= 0.0:
            raise DesignError(f"D = {D}: p_valid must be positive, got {p_valid_by_D[D]}")
    cache = {}
    for N in range(int(spec["n_nominal"]), int(max_n) + 1):
        if uniform_over_interval:
            bound, _ = interval_min_power(spec, p_valid_by_D, N, _cache=cache)
            if bound >= target:
                return N
        else:
            s_spec = dict(spec, n_nominal=N)
            inp = PowerInput(s_spec, {D: int(math.floor(N * p_valid_by_D[D])) for D in densities}, "sizing")
            if hypothesis_power(inp)["bound"] >= target:
                return N
    raise DesignError(f"{spec['name']}: could not reach target power {target} up to N = {max_n}")


def conservative_start_projection(counts, h1a_spec=H1A, h1b_spec=H1B, *, alpha=ALPHA):
    """Conservative one-sided Clopper-Pearson lower-bound projection of valid starts from dev/pilot."""
    densities = _spec_densities(h1a_spec)
    p_low = {D: float(cp_lower(counts[D][1], counts[D][0], alpha)) for D in densities}
    n_a = {D: int(math.floor(h1a_spec["n_nominal"] * p_low[D])) for D in densities}
    n_b = {D: int(math.floor(h1b_spec["n_nominal"] * p_low[D])) for D in densities}
    src = (
        f"conservative {100*(1-alpha):.0f}% one-sided Clopper-Pearson lower bound: "
        + ", ".join(f"D = {D}: {counts[D][1]}/{counts[D][0]} -> p_low={p_low[D]:.4f}" for D in densities)
    )
    pa = PowerInput(h1a_spec, n_a, src)
    pb = PowerInput(h1b_spec, n_b, src)
    pa.validate()
    pb.validate()
    check_shared_seeds(pa, pb)
    ra, rb = hypothesis_power(pa), hypothesis_power(pb)
    min_a, worst_na = interval_min_power(h1a_spec, p_low, h1a_spec["n_nominal"])
    min_b, worst_nb = interval_min_power(h1b_spec, p_low, h1b_spec["n_nominal"])
    req_a = required_assigned_count(h1a_spec, p_low)
    req_b = max(req_a, required_assigned_count(h1b_spec, p_low))
    return {
        "p_low": p_low,
        "h1a": ra,
        "h1b": rb,
        "worst_case_interval_bound_h1a": float(min_a),
        "worst_case_interval_n_h1a": worst_na,
        "worst_case_interval_bound_h1b": float(min_b),
        "worst_case_interval_n_h1b": worst_nb,
        "required_assigned_h1a": req_a,
        "required_assigned_h1b": req_b,
        "expansion_needed": bool(req_a > h1a_spec["n_nominal"] or req_b > h1b_spec["n_nominal"]),
    }


def single_power(spec, n, risk=None):
    risk = spec["risk"] if risk is None else risk
    return power_confirm(n, risk) if spec["kind"] == "confirm" else power_exceed(n, risk)


def threshold(spec, n):
    return confirm_threshold(n) if spec["kind"] == "confirm" else exceed_threshold(n)


def hypothesis_power(inp, risk=None):
    """Powers of one hypothesis from the realized correct-start counts."""
    inp.validate()
    spec = inp.spec
    densities = _spec_densities(spec)
    per_D = {D: single_power(spec, n, risk) for D, n in inp.n_valid.items()}
    powers = [per_D[D] for D in densities for _ in range(spec["checks_per_D"])]
    return dict(name=spec["name"], target=TARGET, risk=spec["risk"] if risk is None else risk,
                n_nominal=spec["n_nominal"], n_valid=dict(inp.n_valid), source=inp.source,
                densities=densities,
                thresholds={D: threshold(spec, n) for D, n in inp.n_valid.items()},
                single=per_D, checks=len(powers), bound=boole_lower_bound(powers),
                product=independent_product(powers))


def simultaneous_bound(*results):
    """Lower bound of P(every listed hypothesis is confirmed), free of any dependence assumption:
    Boole over the hypotheses. A separate condition - not the per-hypothesis target."""
    return max(0.0, 1.0 - sum(1.0 - r["bound"] for r in results))


def simulate_joint_power(inp, n_sim, rng, icc=0.0, risk=None):
    """Monte-Carlo joint power of one hypothesis under shared scenarios. Episodes are drawn only
    for correct-start scenarios (n_valid per density, validated against the design). Dependence
    model (an assumption, stated in the output): a scenario s has its own event probability
    q_s ~ Beta with mean `risk` and intra-scenario correlation icc; given q_s the checks of the
    density are independent. icc = 0: independent checks; icc -> 1: identical checks."""
    inp.validate()
    spec = inp.spec
    densities = _spec_densities(spec)
    risk = spec["risk"] if risk is None else risk
    ok = np.ones(n_sim, bool)
    for D in densities:
        n, K = int(inp.n_valid[D]), spec["checks_per_D"]
        thr = threshold(spec, n)
        for i in range(n_sim):
            if not ok[i]:
                continue
            if icc <= 0.0:
                q = np.full(n, risk)
            else:
                k = (1.0 - icc) / icc
                q = rng.beta(risk * k, (1.0 - risk) * k, n)
            x = (rng.random((K, n)) < q[None, :]).sum(axis=1)
            ok[i] = bool(np.all(x <= thr)) if spec["kind"] == "confirm" else bool(np.all(x >= thr))
    return float(ok.mean())


def read_start_counts(path, rho="1.0"):
    """Correct starts per density from a start-state table of the pilot (column unsafe_b_<rho>:
    the ego-lane label at RHO_START). Returns {D: (n, n_valid)}."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            D = int(float(row["D"]))
            n, v = out.get(D, (0, 0))
            out[D] = (n + 1, v + int(not int(float(row[f"unsafe_b_{rho}"]))))
    return out


def report(results, sims, extra):
    L = ["# Power of H1a and H1b (protocol 7.9)", "",
         f"Risk threshold delta = {DELTA:.0%}, one-sided level alpha = {ALPHA}. Target power: {TARGET} for "
         "each hypothesis separately.", ""]
    for r in results:
        densities = tuple(r.get("densities", DENSITIES))
        L += [f"## {r['name']}: {r['checks']} checks, planned true risk {r['risk']:.1%}", "",
              f"- target: {r['target']}",
              f"- nominal budget: {r['n_nominal']} episodes per check",
              f"- realized correct-start episodes per check (source: {r['source']}): "
              + ", ".join(f"D = {D}: {r['n_valid'][D]}" for D in densities),
              "- threshold from n_valid: " + ", ".join(f"D = {D}: {r['thresholds'][D]} events" for D in densities),
              "- power of one check: " + ", ".join(f"D = {D}: {r['single'][D]:.4f}" for D in densities),
              f"- **joint power, lower bound: {r['bound']:.3f}** - sampling assumption: none about the "
              "dependence between checks (Boole's inequality; the checks share scenarios)",
              f"- naive independent approximation (product of the powers of the checks): {r['product']:.3f} - "
              "assumes independent checks, which shared scenarios violate; not the joint power",
              f"- bound against the target: {'met' if r['bound'] >= r['target'] else 'NOT met'}"]
        for icc, value in sims.get(r["name"], []):
            L.append(f"- simulation, shared-scenario model with intra-scenario correlation {icc}: {value:.3f} - "
                     "sampling assumption: exchangeable scenario effect, episodes drawn only for correct starts")
        L.append("")
    L += extra
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Power of H1a / H1b from correct-start episode counts")
    p.add_argument("--config", help="optional main_series.json to synchronize assigned test sizes")
    p.add_argument("--starts", help="start-state table (dev_start_states.csv or pilot start_states.csv)")
    p.add_argument("--n-valid-h1a", type=int, nargs="+",
                   help="realized correct-start episodes of the H1a checks per density")
    p.add_argument("--n-valid-h1b", type=int, nargs="+")
    p.add_argument("--simultaneous-target", type=float, default=TARGET)
    p.add_argument("--n-sim", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out")
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    h1a_spec, h1b_spec = specs_from_config(args.config) if args.config else (H1A, H1B)
    densities = _spec_densities(h1a_spec)

    inputs = [(PowerInput(h1a_spec, {D: h1a_spec["n_nominal"] for D in densities}, "design: every start correct"),
               PowerInput(h1b_spec, {D: h1b_spec["n_nominal"] for D in densities}, "design: every start correct"),
               None)]
    if args.n_valid_h1a and args.n_valid_h1b:
        if len(args.n_valid_h1a) != len(densities) or len(args.n_valid_h1b) != len(densities):
            raise DesignError(f"expected {len(densities)} density counts for D={densities}")
        inputs.append((PowerInput(h1a_spec, dict(zip(densities, args.n_valid_h1a)), "realized counts (command line)"),
                       PowerInput(h1b_spec, dict(zip(densities, args.n_valid_h1b)), "realized counts (command line)"),
                       None))
    if args.starts:
        counts = read_start_counts(args.starts)
        share = {D: counts[D][1] / counts[D][0] for D in densities}
        src = (f"projection from the start states {args.starts}: "
               + ", ".join(f"D = {D}: {counts[D][1]} of {counts[D][0]} correct" for D in densities))
        cons = conservative_start_projection(counts, h1a_spec, h1b_spec)
        inputs.append((PowerInput(h1a_spec, {D: int(np.floor(h1a_spec["n_nominal"] * share[D])) for D in densities}, src),
                       PowerInput(h1b_spec, {D: int(np.floor(h1b_spec["n_nominal"] * share[D])) for D in densities}, src),
                       cons))
    blocks = []
    for a, b, cons in inputs:
        a.validate(), b.validate()
        check_shared_seeds(a, b)
        ra, rb = hypothesis_power(a), hypothesis_power(b)
        sims = {r["name"]: [(icc, simulate_joint_power(inp, args.n_sim, rng, icc))
                            for icc in (0.0, 0.2)] for r, inp in ((ra, a), (rb, b))}
        sim = simultaneous_bound(ra, rb)
        extra_block = [
            "## Simultaneous confirmation of H1a and H1b (a separate condition)", "",
            f"- parameters: target {args.simultaneous_target}, risks {ra['risk']:.1%} (H1a) and {rb['risk']:.1%} (H1b), "
            "the same n_valid as above",
            f"- lower bound without any dependence assumption: 1 - (1 - {ra['bound']:.4f}) - (1 - {rb['bound']:.4f}) = "
            f"**{sim:.4f}** ({'meets' if sim >= args.simultaneous_target else 'does not meet'} {args.simultaneous_target})",
            "- this condition is not part of the plan: the target of 0.8 applies to each hypothesis separately, and the "
            "sample sizes are not changed because of shared scenarios", ""]
        if cons is not None:
            ca, cb = cons["h1a"], cons["h1b"]
            extra_block += [
                "## Conservative 95% Clopper-Pearson lower-bound projection (pre-test sizing gate)", "",
                "- one-sided 95% lower bound on p_valid(D): "
                + ", ".join(f"D = {D}: {cons['p_low'][D]:.4f}" for D in densities),
                f"- H1a conservative n_valid: "
                + ", ".join(f"D = {D}: {ca['n_valid'][D]} (thr <= {ca['thresholds'][D]})" for D in densities)
                + f" -> **Boole lower bound: {ca['bound']:.4f}** "
                f"(uniform min over [floor(N*p_low), N]: **{cons['worst_case_interval_bound_h1a']:.4f}**, "
                f"{'met' if cons['worst_case_interval_bound_h1a'] >= TARGET else 'NOT met'})",
                f"- H1b conservative n_valid: "
                + ", ".join(f"D = {D}: {cb['n_valid'][D]} (thr >= {cb['thresholds'][D]})" for D in densities)
                + f" -> **Boole lower bound: {cb['bound']:.4f}** "
                f"(uniform min over [floor(N*p_low), N]: **{cons['worst_case_interval_bound_h1b']:.4f}**, "
                f"{'met' if cons['worst_case_interval_bound_h1b'] >= TARGET else 'NOT met'})",
                f"- required assigned episodes for target {TARGET} uniformly across [floor(N*p_low), N]: "
                f"H1a >= {cons['required_assigned_h1a']} (planned {h1a_spec['n_nominal']}), "
                f"H1b >= {cons['required_assigned_h1b']} (planned {h1b_spec['n_nominal']}); "
                f"pre-test list expansion needed: **{'YES' if cons['expansion_needed'] else 'NO'}**",
                "- semantics: planned counts are fixed lists of assigned test episodes synchronized with "
                "configs/main_series.json and analysis/design.py; no episodes are added after opening test.", ""]
        blocks.append(report([ra, rb], sims, extra_block))
    text = "\n".join(blocks)
    sys.stdout.write(text)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
