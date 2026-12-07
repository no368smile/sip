import pulp
import pandas as pd

# ==============================================================================
# 1. UNDERGROUND MINE GEOMETRY & HORIZONS (2 LEVELS x 3 STOPES = 6 STOPES)
#    Sublevel Open Stoping (SLOS) with Paste Backfill:
#    S3_Secondary_Center sits between S1_Primary_West and S2_Primary_East on each level.
# ==============================================================================
levels = ["L400_Upper", "L450_Deep"]
stopes = ["S1_Primary_West", "S2_Primary_East", "S3_Secondary_Center"]
periods = [1, 2, 3]  # Planning Years 1 to 3
scenarios = ["S1_Adverse_Dilution", "S2_Base_Case", "S3_HighGrade_Ext"]
prob = 1.0 / len(scenarios)

STOPE_TONS = 150.0  # kt per stope

# Geological realizations: (Au grade g/t, Deleterious Impurity %)
geology = {
    ("L400_Upper", "S1_Primary_West"): {
        "S1_Adverse_Dilution": (3.0, 1.4),
        "S2_Base_Case":        (3.2, 1.2),
        "S3_HighGrade_Ext":    (3.4, 1.0),
    },
    ("L400_Upper", "S2_Primary_East"): {
        "S1_Adverse_Dilution": (2.8, 1.4),
        "S2_Base_Case":        (3.0, 1.2),
        "S3_HighGrade_Ext":    (3.2, 1.0),
    },
    ("L400_Upper", "S3_Secondary_Center"): {
        "S1_Adverse_Dilution": (3.5, 1.5),
        "S2_Base_Case":        (3.7, 1.3),
        "S3_HighGrade_Ext":    (3.9, 1.1),
    },
    ("L450_Deep", "S1_Primary_West"): {
        "S1_Adverse_Dilution": (4.0, 2.0),
        "S2_Base_Case":        (4.3, 1.8),
        "S3_HighGrade_Ext":    (4.6, 1.6),
    },
    ("L450_Deep", "S2_Primary_East"): {
        # High base-case grade, but severe hangingwall sloughing / shear dilution risk
        "S1_Adverse_Dilution": (0.8, 6.5),
        "S2_Base_Case":        (5.2, 2.2),
        "S3_HighGrade_Ext":    (6.4, 1.4),
    },
    ("L450_Deep", "S3_Secondary_Center"): {
        "S1_Adverse_Dilution": (4.8, 1.9),
        "S2_Base_Case":        (5.2, 1.7),
        "S3_HighGrade_Ext":    (5.6, 1.5),
    },
}

# Lateral & decline development advance required before stope extraction (meters)
dev_meters = {
    ("L400_Upper", "S1_Primary_West"):     90.0,
    ("L400_Upper", "S2_Primary_East"):     90.0,
    ("L400_Upper", "S3_Secondary_Center"): 40.0,   # Uses existing footwall drive
    ("L450_Deep",  "S1_Primary_West"):     150.0,  # Decline extension + crosscut
    ("L450_Deep",  "S2_Primary_East"):     150.0,  # Decline extension + crosscut
    ("L450_Deep",  "S3_Secondary_Center"): 50.0,
}

# ==============================================================================
# 2. UNDERGROUND ENGINEERING, MILLING & RISK PARAMETERS (AUD $M)
# ==============================================================================
GOLD_PRICE = 0.115          # AUD $M/kg Au (100 kt * 1 g/t = 100 kg)
STOPING_PASTE_COST = 0.055  # AUD $M/kt ($55/t bogging, hauling & paste backfill)
DEV_COST_PER_M = 0.006      # AUD $M/m ($6,000/m lateral & decline development)
MILL_COST = 0.035           # AUD $M/kt ($35/t processing cost)
RECOVERY = 0.92             # 92% metallurgical recovery

MILL_TARGET_TONS = 300.0    # kt/yr mill throughput target (2 stopes/yr)
MAX_IMPURITY_PCT = 2.00     # % deleterious impurity ceiling at mill
MAX_STOPES_PER_YR = 2       # Hoisting / bogging fleet cap (stopes/yr)
JUMBO_DEV_CAP_M = 260.0     # Annual jumbo development advance cap (m/yr)

ECON_DISC = 0.10            # Financial discount rate (10% p.a.)
RISK_DISC = 0.25            # Geological risk discount rate (25% p.a.)
PENALTY_SHORTFALL = 0.140   # AUD $M/kt mill feed shortfall penalty
PENALTY_IMPURITY = 0.150    # AUD $M/(kt * %) impurity spec breach penalty


# ==============================================================================
# 3. TWO-STAGE STOCHASTIC MILP ENGINE (AND DETERMINISTIC STRESS-TEST EVALUATOR)
# ==============================================================================
def solve_underground_sip(model_name, fixed_schedule=None):
    model = pulp.LpProblem(model_name, pulp.LpMaximize)

    # Stage-1 Binary Variables (No scenario index s): Stope extraction schedule
    x = pulp.LpVariable.dicts(
        "ExtractStope",
        ((lvl, stp, t) for lvl in levels for stp in stopes for t in periods),
        cat="Binary",
    )
    if fixed_schedule is not None:
        for (lvl, stp, t), val in fixed_schedule.items():
            model += x[(lvl, stp, t)] == val, f"LockSched_{lvl}_{stp}_{t}"

    # Stage-2 Continuous Recourse Variables (Scenario-dependent): Ore vs. waste routing
    y_mill = pulp.LpVariable.dicts(
        "ToMill",
        ((lvl, stp, t, s) for lvl in levels for stp in stopes for t in periods for s in scenarios),
        lowBound=0,
    )
    y_waste = pulp.LpVariable.dicts(
        "ToWasteStockpile",
        ((lvl, stp, t, s) for lvl in levels for stp in stopes for t in periods for s in scenarios),
        lowBound=0,
    )
    l_ton = pulp.LpVariable.dicts("MillShortfall_kt", ((t, s) for t in periods for s in scenarios), lowBound=0)
    u_imp = pulp.LpVariable.dicts("ImpurityBreach_ktPct", ((t, s) for t in periods for s in scenarios), lowBound=0)

    # Objective: Expected Discounted Cash Flow minus Risk-Discounted Penalties
    part1_npv, part2_pen = 0, 0
    for t in periods:
        df_econ = 1.0 / ((1.0 + ECON_DISC) ** (t - 1))
        df_risk = 1.0 / ((1.0 + RISK_DISC) ** (t - 1))

        # Stage-1 Stoping, Paste Fill & Development CapEx/OpEx
        part1_npv -= pulp.lpSum(
            df_econ * (STOPING_PASTE_COST * STOPE_TONS + DEV_COST_PER_M * dev_meters[(lvl, stp)]) * x[(lvl, stp, t)]
            for lvl in levels for stp in stopes
        )
        for s in scenarios:
            rev_ts = pulp.lpSum(
                df_econ * GOLD_PRICE * RECOVERY * geology[(lvl, stp)][s][0] * y_mill[(lvl, stp, t, s)]
                for lvl in levels for stp in stopes
            )
            proc_ts = pulp.lpSum(
                df_econ * MILL_COST * y_mill[(lvl, stp, t, s)]
                for lvl in levels for stp in stopes
            )
            part1_npv += prob * (rev_ts - proc_ts)
            part2_pen += prob * (
                (PENALTY_SHORTFALL * df_risk) * l_ton[(t, s)]
                + (PENALTY_IMPURITY * df_risk) * u_imp[(t, s)]
            )

    model += part1_npv - part2_pen

    # (1) Mine each stope at most once
    for lvl in levels:
        for stp in stopes:
            model += pulp.lpSum(x[(lvl, stp, t)] for t in periods) <= 1, f"Once_{lvl}_{stp}"

    # (2) Primary-Secondary Stope Sequence + 1-Period Paste Fill Curing Lag (tau <= t - 1)
    for lvl in levels:
        for t in periods:
            model += (
                x[(lvl, "S3_Secondary_Center", t)]
                <= pulp.lpSum(x[(lvl, "S1_Primary_West", tau)] for tau in periods if tau <= t - 1),
                f"PasteCure_West_{lvl}_{t}",
            )
            model += (
                x[(lvl, "S3_Secondary_Center", t)]
                <= pulp.lpSum(x[(lvl, "S2_Primary_East", tau)] for tau in periods if tau <= t - 1),
                f"PasteCure_East_{lvl}_{t}",
            )

    # (3) Annual Jumbo Development Advance Cap (m/yr) & Hoisting/Stope Cap
    for t in periods:
        model += (
            pulp.lpSum(dev_meters[(lvl, stp)] * x[(lvl, stp, t)] for lvl in levels for stp in stopes)
            <= JUMBO_DEV_CAP_M,
            f"JumboDevCap_{t}",
        )
        model += (
            pulp.lpSum(x[(lvl, stp, t)] for lvl in levels for stp in stopes) <= MAX_STOPES_PER_YR,
            f"HoistCap_{t}",
        )

    # (4) Dynamic Ore/Waste Routing (Post-Grade-Control Recourse)
    for lvl in levels:
        for stp in stopes:
            for t in periods:
                for s in scenarios:
                    model += (
                        y_mill[(lvl, stp, t, s)] + y_waste[(lvl, stp, t, s)] == STOPE_TONS * x[(lvl, stp, t)],
                        f"RouteBal_{lvl}_{stp}_{t}_{s}",
                    )

    # (5) Mill Feed Target & Deleterious Impurity Blending Ceiling
    for t in periods:
        for s in scenarios:
            tot_mill = pulp.lpSum(y_mill[(lvl, stp, t, s)] for lvl in levels for stp in stopes)
            tot_imp = pulp.lpSum(geology[(lvl, stp)][s][1] * y_mill[(lvl, stp, t, s)] for lvl in levels for stp in stopes)
            model += tot_mill + l_ton[(t, s)] >= MILL_TARGET_TONS, f"MillTarget_{t}_{s}"
            model += tot_imp <= MAX_IMPURITY_PCT * tot_mill + u_imp[(t, s)], f"ImpurityCap_{t}_{s}"

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    sched = {(lvl, stp, t): round(pulp.value(x[(lvl, stp, t)])) for lvl in levels for stp in stopes for t in periods}
    scen_npv = {}
    for s in scenarios:
        npv_s = 0.0
        for t in periods:
            df_econ = 1.0 / ((1.0 + ECON_DISC) ** (t - 1))
            df_risk = 1.0 / ((1.0 + RISK_DISC) ** (t - 1))
            c1 = sum(
                df_econ * (STOPING_PASTE_COST * STOPE_TONS + DEV_COST_PER_M * dev_meters[(lvl, stp)]) * sched[(lvl, stp, t)]
                for lvl in levels for stp in stopes
            )
            rev = sum(
                df_econ * GOLD_PRICE * RECOVERY * geology[(lvl, stp)][s][0] * pulp.value(y_mill[(lvl, stp, t, s)])
                for lvl in levels for stp in stopes
            )
            prc = sum(
                df_econ * MILL_COST * pulp.value(y_mill[(lvl, stp, t, s)])
                for lvl in levels for stp in stopes
            )
            pen = (PENALTY_SHORTFALL * df_risk) * pulp.value(l_ton[(t, s)]) + (PENALTY_IMPURITY * df_risk) * pulp.value(u_imp[(t, s)])
            npv_s += rev - c1 - prc - pen
        scen_npv[s] = npv_s

    return pulp.value(model.objective), sched, scen_npv


# ==============================================================================
# 4. SOLVE & COMPARE: DETERMINISTIC BASE-CASE vs. STOCHASTIC (SIP)
# ==============================================================================
sip_npv, sip_sched, sip_scen_npv = solve_underground_sip("Underground_SIP")

# Solve Traditional Deterministic Schedule on Base-Case Geology
det_model = pulp.LpProblem("Underground_Deterministic", pulp.LpMaximize)
xd = pulp.LpVariable.dicts("DetStope", ((lvl, stp, t) for lvl in levels for stp in stopes for t in periods), cat="Binary")
yd = pulp.LpVariable.dicts("DetMill", ((lvl, stp, t) for lvl in levels for stp in stopes for t in periods), lowBound=0)
ld = pulp.LpVariable.dicts("DetShort", periods, lowBound=0)
ud = pulp.LpVariable.dicts("DetImp", periods, lowBound=0)

det_obj = 0
for t in periods:
    df_econ = 1.0 / ((1.0 + ECON_DISC) ** (t - 1))
    df_risk = 1.0 / ((1.0 + RISK_DISC) ** (t - 1))
    det_obj -= pulp.lpSum(
        df_econ * (STOPING_PASTE_COST * STOPE_TONS + DEV_COST_PER_M * dev_meters[(lvl, stp)]) * xd[(lvl, stp, t)]
        for lvl in levels for stp in stopes
    )
    det_obj += pulp.lpSum(
        df_econ * (GOLD_PRICE * RECOVERY * geology[(lvl, stp)]["S2_Base_Case"][0] - MILL_COST) * yd[(lvl, stp, t)]
        for lvl in levels for stp in stopes
    )
    det_obj -= (PENALTY_SHORTFALL * df_risk) * ld[t] + (PENALTY_IMPURITY * df_risk) * ud[t]

det_model += det_obj
for lvl in levels:
    for stp in stopes:
        det_model += pulp.lpSum(xd[(lvl, stp, t)] for t in periods) <= 1
for lvl in levels:
    for t in periods:
        det_model += xd[(lvl, "S3_Secondary_Center", t)] <= pulp.lpSum(xd[(lvl, "S1_Primary_West", tau)] for tau in periods if tau <= t - 1)
        det_model += xd[(lvl, "S3_Secondary_Center", t)] <= pulp.lpSum(xd[(lvl, "S2_Primary_East", tau)] for tau in periods if tau <= t - 1)
for t in periods:
    det_model += pulp.lpSum(dev_meters[(lvl, stp)] * xd[(lvl, stp, t)] for lvl in levels for stp in stopes) <= JUMBO_DEV_CAP_M
    det_model += pulp.lpSum(xd[(lvl, stp, t)] for lvl in levels for stp in stopes) <= MAX_STOPES_PER_YR
    for lvl in levels:
        for stp in stopes:
            det_model += yd[(lvl, stp, t)] <= STOPE_TONS * xd[(lvl, stp, t)]
    det_model += pulp.lpSum(yd[(lvl, stp, t)] for lvl in levels for stp in stopes) + ld[t] >= MILL_TARGET_TONS
    det_model += (
        pulp.lpSum(geology[(lvl, stp)]["S2_Base_Case"][1] * yd[(lvl, stp, t)] for lvl in levels for stp in stopes)
        <= MAX_IMPURITY_PCT * pulp.lpSum(yd[(lvl, stp, t)] for lvl in levels for stp in stopes) + ud[t]
    )

det_model.solve(pulp.PULP_CBC_CMD(msg=False))
det_paper_npv = pulp.value(det_model.objective)
det_sched = {(lvl, stp, t): round(pulp.value(xd[(lvl, stp, t)])) for lvl in levels for stp in stopes for t in periods}
det_real_npv, _, det_scen_npv = solve_underground_sip("Underground_Det_StressTest", fixed_schedule=det_sched)

# Print Clean Executive & Engineering Comparison
print("=== 1. UNDERGROUND STOPE EXTRACTION SEQUENCE & JUMBO ADVANCE ===")
rows = []
for t in periods:
    d_st = [f"{l}:{s}" for l in levels for s in stopes if det_sched[(l, s, t)] == 1]
    s_st = [f"{l}:{s}" for l in levels for s in stopes if sip_sched[(l, s, t)] == 1]
    s_dev = sum(dev_meters[(l, s)] for l in levels for s in stopes if sip_sched[(l, s, t)] == 1)
    rows.append({
        "Year": f"Year {t}",
        "Deterministic Plan": " + ".join(d_st),
        "Stochastic Plan (SIP)": " + ".join(s_st),
        "Jumbo Advance": f"{s_dev:.0f}m / {JUMBO_DEV_CAP_M:.0f}m",
    })
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== 2. MULTI-SCENARIO STRESS TEST (AUD $M) ===")
s_rows = []
for s in scenarios:
    s_rows.append({
        "Geological Scenario": s,
        "Det. NPV": f"${det_scen_npv[s]:.2f}M",
        "SIP NPV": f"${sip_scen_npv[s]:.2f}M",
        "Downside / Value Delta": f"{sip_scen_npv[s] - det_scen_npv[s]:+.2f}M",
    })
print(pd.DataFrame(s_rows).to_string(index=False))
print(f"\nDeterministic 'Paper' NPV: ${det_paper_npv:.2f}M  -->  Realized Expected NPV: ${det_real_npv:.2f}M")
print(f"Stochastic (SIP) Expected NPV: ${sip_npv:.2f}M  (Net VSS Uplift: +${sip_npv - det_real_npv:.2f}M)")