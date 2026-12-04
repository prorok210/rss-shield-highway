# Statistical plan on pilot data (protocol 7.9)

Design mode: **pilot** (diagnostic: the pre-registered design completeness is not enforced).

Input: `runs/pilot_run/stats/episodes.csv`, 168 episodes. Parametric bootstrap: 199 replicates; two-way cluster bootstrap: 999; H1 difference: 2000. Pilot policies are not trained: the numbers show that every step of the plan is computed, not that H1-H3 hold.

## Part I. Confirmatory hypothesis checks (H1–H3), control M5 and secondary analyses

## H1: checks on episodes with a correct start

Start rule and classification rho: `experiments/h1.py` (correct start at rho = 1.0 s for every arm; Baseline 2 classified at the reference rho = 1.0 s). `rho_cls` is the rho used for the categories.

| arm | D | rho | unit | n | n_valid | CR_total | events CR_ego_op | rho_cls | upper 95 % | lower 95 % | decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 10.0000 | 0.4 | A:10:0 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| A | 10.0000 | 0.4 | A:10:1 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| A | 10.0000 | 0.6 | A:10:0 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| A | 10.0000 | 0.6 | A:10:1 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| A | 10.0000 | 1.0 | A:10:0 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| A | 10.0000 | 1.0 | A:10:1 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| A | 25.0000 | 0.4 | A:25:0 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| A | 25.0000 | 0.4 | A:25:1 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| A | 25.0000 | 0.6 | A:25:0 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| A | 25.0000 | 0.6 | A:25:1 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| A | 25.0000 | 1.0 | A:25:0 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| A | 25.0000 | 1.0 | A:25:1 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| A | 40.0000 | 0.4 | A:40:0 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| A | 40.0000 | 0.4 | A:40:1 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| A | 40.0000 | 0.6 | A:40:0 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| A | 40.0000 | 0.6 | A:40:1 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| A | 40.0000 | 1.0 | A:40:0 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| A | 40.0000 | 1.0 | A:40:1 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B | 10.0000 | 0.4 | B:10:0.4:0 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| B | 10.0000 | 0.4 | B:10:0.4:1 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| B | 10.0000 | 0.6 | B:10:0.6:0 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| B | 10.0000 | 0.6 | B:10:0.6:1 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| B | 10.0000 | 1.0 | B:10:1.0:0 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B | 10.0000 | 1.0 | B:10:1.0:1 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B | 25.0000 | 0.4 | B:25:0.4:0 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| B | 25.0000 | 0.4 | B:25:0.4:1 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| B | 25.0000 | 0.6 | B:25:0.6:0 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| B | 25.0000 | 0.6 | B:25:0.6:1 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| B | 25.0000 | 1.0 | B:25:1.0:0 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B | 25.0000 | 1.0 | B:25:1.0:1 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B | 40.0000 | 0.4 | B:40:0.4:0 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| B | 40.0000 | 0.4 | B:40:0.4:1 | 4 | 4 | 0.0000 | 0 | 0.4 | 0.5271 | 0.0000 | insufficient |
| B | 40.0000 | 0.6 | B:40:0.6:0 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| B | 40.0000 | 0.6 | B:40:0.6:1 | 4 | 4 | 0.0000 | 0 | 0.6 | 0.5271 | 0.0000 | insufficient |
| B | 40.0000 | 1.0 | B:40:1.0:0 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B | 40.0000 | 1.0 | B:40:1.0:1 | 4 | 4 | 0.0000 | 0 | 1.0 | 0.5271 | 0.0000 | insufficient |
| B2 | 10.0000 | — | B2:10:0 | 4 | 4 | 1.0000 | 4 | 1.0 | 1.0000 | 0.4729 | exceeded |
| B2 | 10.0000 | — | B2:10:1 | 4 | 4 | 1.0000 | 4 | 1.0 | 1.0000 | 0.4729 | exceeded |
| B2 | 25.0000 | — | B2:25:0 | 4 | 4 | 1.0000 | 4 | 1.0 | 1.0000 | 0.4729 | exceeded |
| B2 | 25.0000 | — | B2:25:1 | 4 | 4 | 1.0000 | 4 | 1.0 | 1.0000 | 0.4729 | exceeded |
| B2 | 40.0000 | — | B2:40:0 | 4 | 4 | 1.0000 | 4 | 1.0 | 1.0000 | 0.4729 | exceeded |
| B2 | 40.0000 | — | B2:40:1 | 4 | 4 | 0.7500 | 3 | 1.0 | 0.9873 | 0.2486 | exceeded |

H1a (IUT over the 24 checks with rho in {0.6; 1.0}): **not confirmed** (0 confirmed, 0 exceeded). H1b (IUT over the 6 Baseline 2 checks): **confirmed** (6 exceeded, 0 confirmed). Checks with rho = 0.4 are the boundary level and checks with rho in {0.1; 0.2} violate rho >= tau_eff: both are descriptive and outside the H1a decision.

Descriptive difference CR_ego_op(Proposed, mode B) − CR_ego_op(Baseline 2) on the common correct-start scenarios, two-factor cluster bootstrap (shared scenario multiplicities):

| D | rho | difference | lower 95 % | upper 95 % | common scenarios | extra B2 excluded | policies (Proposed, Baseline 2) |
|---|---|---|---|---|---|---|---|
| 10.0000 | 0.6000 | -1.0000 | -1.0000 | -1.0000 | 4 | 0 | 2, 2 |
| 10.0000 | 1.0000 | -1.0000 | -1.0000 | -1.0000 | 4 | 0 | 2, 2 |
| 25.0000 | 0.6000 | -1.0000 | -1.0000 | -1.0000 | 4 | 0 | 2, 2 |
| 25.0000 | 1.0000 | -1.0000 | -1.0000 | -1.0000 | 4 | 0 | 2, 2 |
| 40.0000 | 0.6000 | -0.8750 | -1.0000 | -0.5000 | 4 | 0 | 2, 2 |
| 40.0000 | 1.0000 | -0.8750 | -1.0000 | -0.5000 | 4 | 0 | 2, 2 |

## Descriptive cell summary (all rho levels)

All present arms and rho levels (including descriptive rho in {0.1; 0.2} s and boundary rho = 0.4 s). Descriptive levels rho in {0.1; 0.2} s are reported here and in the H1 table above, and excluded from primary H1a IUT, H2/H3 models, control M5, sensitivity, dispersion, contrasts and Page's test.

| arm | D | rho | role | units | episodes | n_valid | CR_total | CR_ego_op | v_eff | N_exec/E | N_blocked/E | N_att/E | BLCR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 10.0000 | 0.4 | primary (H2/H3) / H1 boundary | 2 | 8 | 8 | 0.0000 | 0.0000 | 12.8872 | 0.0019 | 0.4044 | 0.4107 | 0.9847 |
| A | 10.0000 | 0.6 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 9.3025 | 0.0000 | 0.3664 | 0.3720 | 0.9848 |
| A | 10.0000 | 1.0 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 11.9049 | 0.0006 | 0.3920 | 0.3983 | 0.9840 |
| A | 25.0000 | 0.4 | primary (H2/H3) / H1 boundary | 2 | 8 | 8 | 0.0000 | 0.0000 | 3.7329 | 0.0050 | 0.3325 | 0.3394 | 0.9797 |
| A | 25.0000 | 0.6 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 4.8720 | 0.0063 | 0.3486 | 0.3567 | 0.9772 |
| A | 25.0000 | 1.0 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 2.7548 | 0.0031 | 0.3266 | 0.3335 | 0.9792 |
| A | 40.0000 | 0.4 | primary (H2/H3) / H1 boundary | 2 | 8 | 8 | 0.0000 | 0.0000 | 3.0354 | 0.0025 | 0.2827 | 0.2883 | 0.9805 |
| A | 40.0000 | 0.6 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 2.2591 | 0.0013 | 0.2943 | 0.3012 | 0.9771 |
| A | 40.0000 | 1.0 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 2.1362 | 0.0019 | 0.2881 | 0.2938 | 0.9807 |
| B | 10.0000 | 0.4 | primary (H2/H3) / H1 boundary | 2 | 8 | 8 | 0.0000 | 0.0000 | 15.1512 | 0.0019 | 0.4587 | 0.4618 | 0.9932 |
| B | 10.0000 | 0.6 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 9.3750 | 0.0000 | 0.5072 | 0.5097 | 0.9951 |
| B | 10.0000 | 1.0 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 14.2308 | 0.0000 | 0.4178 | 0.4203 | 0.9940 |
| B | 25.0000 | 0.4 | primary (H2/H3) / H1 boundary | 2 | 8 | 8 | 0.0000 | 0.0000 | 3.5284 | 0.0038 | 0.3529 | 0.3592 | 0.9826 |
| B | 25.0000 | 0.6 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 4.0418 | 0.0057 | 0.4353 | 0.4428 | 0.9830 |
| B | 25.0000 | 1.0 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 1.9435 | 0.0025 | 0.3563 | 0.3619 | 0.9844 |
| B | 40.0000 | 0.4 | primary (H2/H3) / H1 boundary | 2 | 8 | 8 | 0.0000 | 0.0000 | 1.6390 | 0.0025 | 0.2946 | 0.3002 | 0.9812 |
| B | 40.0000 | 0.6 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 3.6915 | 0.0019 | 0.3482 | 0.3525 | 0.9876 |
| B | 40.0000 | 1.0 | primary (H1a, H2/H3) | 2 | 8 | 8 | 0.0000 | 0.0000 | 0.6881 | 0.0038 | 0.3682 | 0.3744 | 0.9832 |
| B2 | 10.0000 | — | H1b | 2 | 8 | 8 | 1.0000 | 1.0000 | 5.7012 | 0.1228 | 0.0000 | 0.5064 | 0.0000 |
| B2 | 25.0000 | — | H1b | 2 | 8 | 8 | 1.0000 | 1.0000 | 1.8507 | 0.1034 | 0.0000 | 0.5201 | 0.0000 |
| B2 | 40.0000 | — | H1b | 2 | 8 | 8 | 0.8750 | 0.8750 | 1.4813 | 0.0687 | 0.0000 | 0.3626 | 0.0000 |

## H2 / H3: seven primary checks

Selected rows: rho in {0.4; 0.6; 1.0} s (mode B for H2, modes A and B for H3 and M5; descriptive rho in {0.1; 0.2} s excluded). Covariates: Dc = (D − 25) / 10, rhoc = rho − 2/3 (grid means), mode = 1 for mode B. One-sided p: parametric bootstrap of the signed likelihood root under the null model; Holm over the seven checks in each analysis; sensitivity: two-way cluster bootstrap that keeps shared scenario ids.

| check | function | model | estimate | SE | signed root | p (bootstrap) | B / B_conv | stationary share | p Holm | converged (via) | sens. estimate | sens. 95 % interval | sens. p | sens. p Holm | outcome |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H2: v_eff ~ rho | `h2_veff_rho` | M1 LMM | -1.6751 | 4.9762 | -0.3361 | 0.3800 | 199 / 199 | 0.000 | 1.0000 | yes (optimizer_success) | -1.6751 | [-11.1639; 7.8986] | 0.3320 | 1.0000 | not established (primary analysis) |
| H2: v_eff ~ D | `h2_veff_D` | M1 LMM | -3.6376 | 1.0135 | -3.1171 | 0.0050 | 199 / 199 | 0.000 | 0.0350 | yes (optimizer_success) | -3.6376 | [-5.7231; -1.3280] | 0.0010 | 0.0070 | established |
| H2: v_eff ~ D x rho | `h2_veff_Dxrho` | M1 LMM | -0.9502 | 4.0630 | -0.2337 | 0.4100 | 199 / 199 | 0.000 | 1.0000 | yes (optimizer_success) | -0.9502 | [-10.8560; 8.9446] | 0.3600 | 1.0000 | not established (primary analysis) |
| H2: N_exec ~ rho | `h2_nexec_rho` | M2 NB2-GLMM | -0.9782 | 0.8307 | -1.2281 | 0.1452 | 199 / 185 | 0.535 | 0.8710 | yes (stationary_gradient) | -0.4468 | [-1.7182; 0.9050] | 0.2480 | 1.0000 | not established (primary analysis) |
| H2: N_exec ~ D | `h2_nexec_D` | M2 NB2-GLMM | 0.3436 | 0.1558 | 2.2624 | 0.9895 | 199 / 189 | 0.418 | 1.0000 | yes (stationary_gradient) | 0.4216 | [0.1023; 0.7531] | 0.9900 | 1.0000 | not established (direction) |
| H3a: N_blocked ~ mode | `h3a_nblocked_mode` | M3 NB2-GLMM | 0.1555 | 0.0824 | 1.8155 | 0.9436 | 199 / 194 | 0.000 | 1.0000 | yes (optimizer_success) | 0.1552 | [-0.0045; 0.3187] | 0.9690 | 1.0000 | not established (direction) |
| H3b: P(block ∣ attempt) ~ mode | `h3b_pblock_mode` | M4 beta-binomial GLMM | 0.4640 | 0.2464 | 1.8102 | 0.9543 | 199 / 196 | 0.046 | 1.0000 | yes (optimizer_success) | 0.5047 | [-0.3551; 1.1873] | 0.8990 | 1.0000 | not established (direction) |

Control (outside the family) `control_natt_mode`, M5: estimate 0.1482, SE 0.0804, one-sided bootstrap p 0.9492, B/B_conv 199/196, converged: True (optimizer_success), stationary share 0.000.

Excluded episodes: E = 0: 0; N_att = 0 (only from M4): 0 of 144.

Pearson dispersion without random effect and overdispersion (Poisson / binomial): N_exec 0.85, N_blocked 2.87, N_att 2.76, blocked_share 0.77.

## Descriptive contrasts and monotonicity (secondary)

Contrast of differences [v_eff(40, 1.0) − v_eff(40, 0.4)] − [v_eff(10, 1.0) − v_eff(10, 0.4)]: -0.0306 [-18.7144; 18.0883] m/s.

| outcome | adjacent levels | difference | 95 % interval |
|---|---|---|---|
| v_eff | rho 0.4 -> 0.6 | -1.0701 | [-6.1500; 3.7242] |
| v_eff | rho 0.6 -> 1 | -0.0820 | [-5.1355; 4.5656] |
| v_eff | D 10 -> 25 | -9.7478 | [-15.9811; -3.5786] |
| v_eff | D 25 -> 40 | -1.1650 | [-2.4257; 0.3885] |
| N_exec | rho 0.4 -> 0.6 | -0.0002 | [-0.0021; 0.0017] |
| N_exec | rho 0.6 -> 1 | -0.0004 | [-0.0019; 0.0010] |
| N_exec | D 10 -> 25 | 0.0033 | [0.0002; 0.0061] |
| N_exec | D 25 -> 40 | -0.0013 | [-0.0040; 0.0019] |

| Page's test (decreasing) | levels | blocks | L | p | method |
|---|---|---|---|---|---|
| v_eff over rho | 0.4/0.6/1 | 6 | 77.0000 | 0.0996 | exact_conditional_ties |
| v_eff over D | 10/25/40 | 6 | 80.0000 | 0.0131 | exact_conditional_ties |
| N_exec over rho | 0.4/0.6/1 | 6 | 74.5000 | 0.2446 | exact_conditional_ties |
| N_exec over D | 10/25/40 | 6 | 67.0000 | 0.9428 | exact_conditional_ties |

## Part II. Out-of-sample evaluation of dev-selected compromise rho*(D) (protocol 7.8)

Strictly separated from confirmatory H1–H3 hypothesis testing above. Parameter rho*(D) is selected ONLY on dev (20 000–20 499) and is NEVER re-selected on test. If no admissible candidate existed on dev for a density D, no substitute is assigned on test.

Dev selection file (`--selected-rho`) was not provided in this invocation.
