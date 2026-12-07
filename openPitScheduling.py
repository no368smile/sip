import pulp
import pandas as pd

# ==============================================================================
# 1. SETS & HORIZONS (WESTERN AUSTRALIAN IRON ORE HUB EXAMPLE)
# ==============================================================================
mines = ["Mine_A", "Mine_B"]
blocks = ["B1_Upper_West", "B2_Upper_East", "B3_Lower_Core"]  # B3 underlies B1 & B2
periods = [1, 2, 3]  # Production Years 1 to 3
scenarios = ["S1_LowFe_HighAl2O3", "S2_Base_Case", "S3_HighFe_LowAl2O3"]
prob = 1.0 / len(scenarios)  # Equal probability weight 1/|S|

# ==============================================================================
# 2. GEOLOGICAL BLOCK SIMULATION DATA
#    Block tonnage = 1,000 kt (1.0 Mt). Format: (Fe grade %, Al2O3 impurity %)
# ==============================================================================
BLOCK_TONS = 1000.0  # kt per block

geology = {
    # Mine_A: High-grade hub, but B2_Upper_East has severe clay/Al2O3 uncertainty
    ("Mine_A", "B1_Upper_West"): {
        "S1_LowFe_HighAl2O3": (57.5, 2.6),
        "S2_Base_Case":       (58.5, 2.3),
        "S3_HighFe_LowAl2O3": (59.5, 2.0),
    },
    ("Mine_A", "B2_Upper_East"): {
        "S1_LowFe_HighAl2O3": (54.5, 4.8),  # High geological risk (clay-rich zone)
        "S2_Base_Case":       (61.5, 2.5),  # Looks attractive in deterministic base case
        "S3_HighFe_LowAl2O3": (63.5, 1.6),
    },
    ("Mine_A", "B3_Lower_Core"): {
        "S1_LowFe_HighAl2O3": (61.5, 2.2),  # High-grade core unlocked after B1 & B2
        "S2_Base_Case":       (62.5, 2.0),
        "S3_HighFe_LowAl2O3": (63.5, 1.8),
    },
    # Mine_B: Satellite deposit with steady, low-alumina blending ore
    ("Mine_B", "B1_Upper_West"): {
        "S1_LowFe_HighAl2O3": (57.0, 1.2),
        "S2_Base_Case":       (57.5, 1.0),
        "S3_HighFe_LowAl2O3": (58.0, 0.8),
    },
    ("Mine_B", "B2_Upper_East"): {
        "S1_LowFe_HighAl2O3": (56.5, 1.2),
        "S2_Base_Case":       (57.0, 1.0),
        "S3_HighFe_LowAl2O3": (57.5, 0.8),
    },
    ("Mine_B", "B3_Lower_Core"): {
        "S1_LowFe_HighAl2O3": (57.5, 1.4),
        "S2_Base_Case":       (58.5, 1.3),
        "S3_HighFe_LowAl2O3": (59.5, 1.2),
    },
}

# ==============================================================================
# 3. ECONOMIC, METALLURGICAL & RISK PARAMETERS (AUD $M)
# ==============================================================================
FE_PRICE_PER_PCT = 2.20   # AUD $/t per 1% Fe (~$136.4/t at 62% Fe benchmark)
MINING_COST = 24.0        # AUD $/t mined (incurred in Stage 1 regardless of routing)
PROC_HAUL_COST = 14.0     # AUD $/t processed & hauled to port
RECOVERY = 0.92           # Plant mass/metal yield factor (92%)

PLANT_TARGET_TONS = 2000.0  # kt/yr target plant throughput (2.0 Mtpa)
MAX_AL2O3_PCT = 2.50        # % Al2O3 product specification ceiling
FLEET_CAP_BLOCKS = 2        # Max blocks mined per year across hub (2,000 kt/yr)

ECON_DISC = 0.10          # Financial discount rate (10% p.a.)
RISK_DISC = 0.25          # Geological risk discount rate (25% p.a.)
PENALTY_SHORTFALL = 60.0  # AUD $/t plant feed shortfall penalty
PENALTY_AL2O3 = 45.0      # AUD $/t per 1% Al2O3 above product spec cap


# ==============================================================================
# 4. CORE MODEL BUILDER (SUPPORTS BOTH FULL SIP & FIXED-SCHEDULE EVALUATION)
# ==============================================================================
def run_multi_scenario_model(model_name, fixed_schedule=None):
    """
    If fixed_schedule is None: solves the Two-Stage Stochastic Integer Program (SIP).
    If fixed_schedule is provided: locks Stage-1 mining decisions x[(m, b, t)] and
    evaluates optimal Stage-2 plant routing & penalties across all scenarios.
    """
    model = pulp.LpProblem(model_name, pulp.LpMaximize)

    # Stage 1 Variables (Scenario-independent): Mine block (m, b) in year t
    x = pulp.LpVariable.dicts(
        "MineBlock",
        ((m, b, t) for m in mines for b in blocks for t in periods),
        cat="Binary",
    )

    # If evaluating a deterministic schedule, lock Stage-1 decisions
    if fixed_schedule is not None:
        for (m, b, t), val in fixed_schedule.items():
            model += x[(m, b, t)] == val, f"FixSched_{m}_{b}_{t}"

    # Stage 2 Variables (Scenario-dependent): Dynamic plant feed vs. waste/stockpile
    y_plant = pulp.LpVariable.dicts(
        "ToPlant",
        ((m, b, t, s) for m in mines for b in blocks for t in periods for s in scenarios),
        lowBound=0,
    )
    y_waste = pulp.LpVariable.dicts(
        "ToWaste",
        ((m, b, t, s) for m in mines for b in blocks for t in periods for s in scenarios),
        lowBound=0,
    )
    l_ton = pulp.LpVariable.dicts(
        "FeedShortfall_kt", ((t, s) for t in periods for s in scenarios), lowBound=0
    )
    u_imp = pulp.LpVariable.dicts(
        "ExcessAl2O3_ktPct", ((t, s) for t in periods for s in scenarios), lowBound=0
    )

    # Objective Function (in AUD $M; multiplying $/t * kt by 1e-3 converts to $M)
    part1_expected_npv = 0
    part2_risk_penalty = 0

    for t in periods:
        df_econ = 1.0 / ((1.0 + ECON_DISC) ** (t - 1))
        df_risk = 1.0 / ((1.0 + RISK_DISC) ** (t - 1))

        # Stage-1 Mining Cost
        part1_expected_npv -= pulp.lpSum(
            df_econ * (MINING_COST * 1e-3) * BLOCK_TONS * x[(m, b, t)]
            for m in mines for b in blocks
        )

        for s in scenarios:
            # Stage-2 Revenue & Processing/Haulage Cost
            rev_ts = pulp.lpSum(
                df_econ * (FE_PRICE_PER_PCT * 1e-3) * RECOVERY * geology[(m, b)][s][0] * y_plant[(m, b, t, s)]
                for m in mines for b in blocks
            )
            proc_ts = pulp.lpSum(
                df_econ * (PROC_HAUL_COST * 1e-3) * y_plant[(m, b, t, s)]
                for m in mines for b in blocks
            )
            part1_expected_npv += prob * (rev_ts - proc_ts)

            # Stage-2 Risk-Discounted Deviation Penalties
            pen_ts = (
                (PENALTY_SHORTFALL * 1e-3 * df_risk) * l_ton[(t, s)]
                + (PENALTY_AL2O3 * 1e-3 * df_risk) * u_imp[(t, s)]
            )
            part2_risk_penalty += prob * pen_ts

    model += part1_expected_npv - part2_risk_penalty

    # Constraints
    # (1) Mine each block at most once
    for m in mines:
        for b in blocks:
            model += pulp.lpSum(x[(m, b, t)] for t in periods) <= 1, f"Once_{m}_{b}"

    # (2) Geotechnical precedence: Must mine upper B1 & B2 before lower B3
    for m in mines:
        for t in periods:
            model += x[(m, "B3_Lower_Core", t)] <= pulp.lpSum(
                x[(m, "B1_Upper_West", tau)] for tau in periods if tau <= t
            ), f"Prec_B1_{m}_{t}"
            model += x[(m, "B3_Lower_Core", t)] <= pulp.lpSum(
                x[(m, "B2_Upper_East", tau)] for tau in periods if tau <= t
            ), f"Prec_B2_{m}_{t}"

    # (3) Annual hub fleet mining capacity
    for t in periods:
        model += (
            pulp.lpSum(x[(m, b, t)] for m in mines for b in blocks) <= FLEET_CAP_BLOCKS,
            f"FleetCap_{t}",
        )

    # (4) Dynamic material routing (no fixed cut-off grade required)
    for m in mines:
        for b in blocks:
            for t in periods:
                for s in scenarios:
                    model += (
                        y_plant[(m, b, t, s)] + y_waste[(m, b, t, s)] == BLOCK_TONS * x[(m, b, t)],
                        f"MaterialBalance_{m}_{b}_{t}_{s}",
                    )

    # (5) Annual plant feed target & Al2O3 blending specification cap
    for t in periods:
        for s in scenarios:
            total_plant_tons = pulp.lpSum(
                y_plant[(m, b, t, s)] for m in mines for b in blocks
            )
            total_al2o3_units = pulp.lpSum(
                geology[(m, b)][s][1] * y_plant[(m, b, t, s)] for m in mines for b in blocks
            )
            model += (
                total_plant_tons + l_ton[(t, s)] >= PLANT_TARGET_TONS,
                f"PlantTarget_{t}_{s}",
            )
            model += (
                total_al2o3_units <= MAX_AL2O3_PCT * total_plant_tons + u_imp[(t, s)],
                f"Al2O3Cap_{t}_{s}",
            )

    model.solve(pulp.PULP_CBC_CMD(msg=False))

    # Extract results & scenario-level metrics
    sched = {(m, b, t): round(pulp.value(x[(m, b, t)])) for m in mines for b in blocks for t in periods}
    scen_npv = {}
    scen_shortfall = {}
    scen_excess_al2o3 = {}

    for s in scenarios:
        npv_s = 0.0
        for t in periods:
            df_econ = 1.0 / ((1.0 + ECON_DISC) ** (t - 1))
            df_risk = 1.0 / ((1.0 + RISK_DISC) ** (t - 1))
            mine_c = sum(
                df_econ * (MINING_COST * 1e-3) * BLOCK_TONS * sched[(m, b, t)]
                for m in mines for b in blocks
            )
            rev_s = sum(
                df_econ * (FE_PRICE_PER_PCT * 1e-3) * RECOVERY * geology[(m, b)][s][0] * pulp.value(y_plant[(m, b, t, s)])
                for m in mines for b in blocks
            )
            proc_s = sum(
                df_econ * (PROC_HAUL_COST * 1e-3) * pulp.value(y_plant[(m, b, t, s)])
                for m in mines for b in blocks
            )
            pen_s = (
                (PENALTY_SHORTFALL * 1e-3 * df_risk) * pulp.value(l_ton[(t, s)])
                + (PENALTY_AL2O3 * 1e-3 * df_risk) * pulp.value(u_imp[(t, s)])
            )
            npv_s += (rev_s - mine_c - proc_s - pen_s)

        scen_npv[s] = npv_s
        scen_shortfall[s] = sum(pulp.value(l_ton[(t, s)]) for t in periods)
        scen_excess_al2o3[s] = sum(pulp.value(u_imp[(t, s)]) for t in periods)

    return {
        "objective_npv": pulp.value(model.objective),
        "schedule": sched,
        "y_plant": y_plant,
        "y_waste": y_waste,
        "l_ton": l_ton,
        "u_imp": u_imp,
        "scen_npv": scen_npv,
        "scen_shortfall": scen_shortfall,
        "scen_excess_al2o3": scen_excess_al2o3,
    }


# ==============================================================================
# 5. SOLVE: (A) STOCHASTIC PLAN vs. (B) TRADITIONAL DETERMINISTIC PLAN
# ==============================================================================
# (A) Solve full Two-Stage Stochastic Optimization (SIP)
sip_res = run_multi_scenario_model("WA_IronOre_SIP")

# (B) Solve Traditional Deterministic Model using Base-Case (Mean) Geology
det_model = pulp.LpProblem("WA_IronOre_Deterministic_BaseCase", pulp.LpMaximize)
x_det = pulp.LpVariable.dicts(
    "DetMine", ((m, b, t) for m in mines for b in blocks for t in periods), cat="Binary"
)
y_det = pulp.LpVariable.dicts(
    "DetPlant", ((m, b, t) for m in mines for b in blocks for t in periods), lowBound=0
)
l_det = pulp.LpVariable.dicts("DetShort", periods, lowBound=0)
u_det = pulp.LpVariable.dicts("DetAl2O3", periods, lowBound=0)

det_obj = 0
for t in periods:
    df_econ = 1.0 / ((1.0 + ECON_DISC) ** (t - 1))
    df_risk = 1.0 / ((1.0 + RISK_DISC) ** (t - 1))
    det_obj -= pulp.lpSum(
        df_econ * (MINING_COST * 1e-3) * BLOCK_TONS * x_det[(m, b, t)]
        for m in mines for b in blocks
    )
    det_obj += pulp.lpSum(
        df_econ * ((FE_PRICE_PER_PCT * RECOVERY * geology[(m, b)]["S2_Base_Case"][0] - PROC_HAUL_COST) * 1e-3) * y_det[(m, b, t)]
        for m in mines for b in blocks
    )
    det_obj -= (PENALTY_SHORTFALL * 1e-3 * df_risk) * l_det[t] + (PENALTY_AL2O3 * 1e-3 * df_risk) * u_det[t]

det_model += det_obj
for m in mines:
    for b in blocks:
        det_model += pulp.lpSum(x_det[(m, b, t)] for t in periods) <= 1
for m in mines:
    for t in periods:
        det_model += x_det[(m, "B3_Lower_Core", t)] <= pulp.lpSum(x_det[(m, "B1_Upper_West", tau)] for tau in periods if tau <= t)
        det_model += x_det[(m, "B3_Lower_Core", t)] <= pulp.lpSum(x_det[(m, "B2_Upper_East", tau)] for tau in periods if tau <= t)
for t in periods:
    det_model += pulp.lpSum(x_det[(m, b, t)] for m in mines for b in blocks) <= FLEET_CAP_BLOCKS
    for m in mines:
        for b in blocks:
            det_model += y_det[(m, b, t)] <= BLOCK_TONS * x_det[(m, b, t)]
    det_model += pulp.lpSum(y_det[(m, b, t)] for m in mines for b in blocks) + l_det[t] >= PLANT_TARGET_TONS
    det_model += (
        pulp.lpSum(geology[(m, b)]["S2_Base_Case"][1] * y_det[(m, b, t)] for m in mines for b in blocks)
        <= MAX_AL2O3_PCT * pulp.lpSum(y_det[(m, b, t)] for m in mines for b in blocks) + u_det[t]
    )

det_model.solve(pulp.PULP_CBC_CMD(msg=False))
det_base_npv = pulp.value(det_model.objective)
det_schedule = {(m, b, t): round(pulp.value(x_det[(m, b, t)])) for m in mines for b in blocks for t in periods}

# Stress-test the rigid Deterministic Schedule across all 3 geological scenarios
det_eval = run_multi_scenario_model("WA_IronOre_Det_StressTest", fixed_schedule=det_schedule)


# ==============================================================================
# 6. EXECUTIVE OUTPUT & STRESS-TEST COMPARISON
# ==============================================================================
print("=" * 82)
print("1. STAGE-1 MINING SCHEDULE COMPARISON (RIGID EXTRACTION SEQUENCE)")
print("=" * 82)
sched_comp = []
for t in periods:
    det_blocks = [f"{m}:{b}" for m in mines for b in blocks if det_schedule[(m, b, t)] == 1]
    sip_blocks = [f"{m}:{b}" for m in mines for b in blocks if sip_res["schedule"][(m, b, t)] == 1]
    sched_comp.append({
        "Year": f"Year {t}",
        "Deterministic Plan (Base-Case)": " + ".join(det_blocks),
        "Stochastic Plan (SIP)": " + ".join(sip_blocks),
    })
print(pd.DataFrame(sched_comp).to_string(index=False))

print("\n" + "=" * 82)
print("2. MULTI-SCENARIO STRESS TEST: DETERMINISTIC COLLAPSE vs. STOCHASTIC ROBUSTNESS")
print("=" * 82)
perf_rows = []
for s in scenarios:
    perf_rows.append({
        "Geological Scenario": s,
        "Det. NPV ($M)": f"${det_eval['scen_npv'][s]:.2f}M",
        "SIP NPV ($M)": f"${sip_res['scen_npv'][s]:.2f}M",
        "NPV Gain ($M)": f"+${sip_res['scen_npv'][s] - det_eval['scen_npv'][s]:.2f}M",
        "Det. Shortfall (kt)": f"{det_eval['scen_shortfall'][s]:.0f}",
        "SIP Shortfall (kt)": f"{sip_res['scen_shortfall'][s]:.0f}",
        "Det. Al2O3 Breach": f"{det_eval['scen_excess_al2o3'][s]:.0f}",
        "SIP Al2O3 Breach": f"{sip_res['scen_excess_al2o3'][s]:.0f}",
    })
print(pd.DataFrame(perf_rows).to_string(index=False))

vss = sip_res["objective_npv"] - det_eval["objective_npv"]
print("\n" + "-" * 82)
print(f"Deterministic 'Paper' NPV (Base Case Illusion):  ${det_base_npv:.2f}M")
print(f"Deterministic 'Realized' Expected NPV:          ${det_eval['objective_npv']:.2f}M")
print(f"Stochastic (SIP) Expected NPV:                  ${sip_res['objective_npv']:.2f}M")
print(f"Value of Stochastic Solution (VSS):            +${vss:.2f}M (+{vss / det_eval['objective_npv'] * 100:.1f}%)")
print("-" * 82)

print("\n" + "=" * 82)
print("3. STOCHASTIC STAGE-2 DYNAMIC BLENDING & ROUTING RESPONSE")
print("=" * 82)
for t in periods:
    print(f"\n--- Year {t} ---")
    for s in scenarios:
        plant_list, waste_list = [], []
        tot_t, tot_al = 0.0, 0.0
        for m in mines:
            for b in blocks:
                if sip_res["schedule"][(m, b, t)] == 1:
                    yp = pulp.value(sip_res["y_plant"][(m, b, t, s)])
                    yw = pulp.value(sip_res["y_waste"][(m, b, t, s)])
                    if yp > 0.1:
                        plant_list.append(f"{m}:{b}({yp:.0f}kt)")
                        tot_t += yp
                        tot_al += yp * geology[(m, b)][s][1]
                    if yw > 0.1:
                        waste_list.append(f"{m}:{b}({yw:.0f}kt)")
        avg_al = (tot_al / tot_t) if tot_t > 0 else 0.0
        print(
            f"  [{s:<18}] Blended Al2O3: {avg_al:.2f}% (Cap {MAX_AL2O3_PCT:.2f}%) | "
            f"Plant: {', '.join(plant_list)} | "
            f"Diverted: {', '.join(waste_list) if waste_list else 'None'}"
        )