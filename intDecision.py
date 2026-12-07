import pulp

# 1. 基础参数定义
scenarios = {
    "S1_贫矿断层": 30,
    "S2_正常矿体": 300,
    "S3_富矿扩储": 540,
}
prob = 1.0 / len(scenarios)  # 等概率权重 1/|S|

TRUCK_CAP = 100       # 单车年运力（万吨）
TRUCK_COST = 115      # 单车购置CapEx（万元）
TARGET = 200          # 选矿厂目标处理量（万吨）
PROFIT_PER_KT = 2.5   # 单位矿石净利润（万元/万吨）
PENALTY_SHORT = 0.5   # 低于目标的惩罚系数 c^-（万元/万吨）
PENALTY_OVER = 1.2    # 高于目标的惩罚系数 c^+（万元/万吨）

# 2. 构建两阶段随机整数规划（SIP）模型
sip_model = pulp.LpProblem("Mining_SIP_Toy", pulp.LpMaximize)

# 第一阶段变量（不含情景下标 s）：购车数量必须为整数
x = pulp.LpVariable("Trucks_Bought", lowBound=0, upBound=5, cat="Integer")

# 第二阶段变量（含情景下标 s）：各情景下的实际运量及目标偏差
v = {s: pulp.LpVariable(f"Processed_{s}", lowBound=0) for s in scenarios}
u = {s: pulp.LpVariable(f"Over_{s}", lowBound=0) for s in scenarios}
l = {s: pulp.LpVariable(f"Under_{s}", lowBound=0) for s in scenarios}

# 目标函数：严格对应论文公式 (1) 的三部分
part1_profit = prob * pulp.lpSum(PROFIT_PER_KT * v[s] for s in scenarios)
part2_penalty = prob * pulp.lpSum(PENALTY_OVER * u[s] + PENALTY_SHORT * l[s] for s in scenarios)
part3_capex = TRUCK_COST * x

sip_model += part1_profit - part2_penalty - part3_capex

# 约束条件：在每个平行宇宙情景下都必须满足物理与平衡限制
for s, ore_avail in scenarios.items():
    sip_model += v[s] <= ore_avail, f"Ore_Limit_{s}"          # 不能超过该情景实际储量
    sip_model += v[s] <= TRUCK_CAP * x, f"Cap_Limit_{s}"      # 不能超过购车总运力
    sip_model += v[s] + l[s] - u[s] == TARGET, f"Balance_{s}" # 实际处理量 + 缺口 - 超量 = 目标

# 求解 SIP 模型
sip_model.solve(pulp.PULP_CBC_CMD(msg=False))

print("=== 1. 同步随机优化 (SIP) 求解结果 ===")
print(f"最优购车数量 (x): {int(pulp.value(x))} 辆")
print(f"预期总净收益 (NPV): {pulp.value(sip_model.objective):.2f} 万元")
for s in scenarios:
    print(f"  [{s}] 实际处理: {pulp.value(v[s]):.0f} 万吨 | "
          f"缺口(l): {pulp.value(l[s]):.0f} | 超量(u): {pulp.value(u[s]):.0f}")

# 3. 对比：传统确定性规划（仅用平均值 290 万吨做决策）
avg_ore = sum(scenarios.values()) / len(scenarios)
det_model = pulp.LpProblem("Mining_Deterministic", pulp.LpMaximize)
x_det = pulp.LpVariable("Trucks_Det", lowBound=0, upBound=5, cat="Integer")
v_det = pulp.LpVariable("Processed_Det", lowBound=0)
u_det = pulp.LpVariable("Over_Det", lowBound=0)
l_det = pulp.LpVariable("Under_Det", lowBound=0)

det_model += (PROFIT_PER_KT * v_det 
              - (PENALTY_OVER * u_det + PENALTY_SHORT * l_det) 
              - TRUCK_COST * x_det)
det_model += v_det <= avg_ore
det_model += v_det <= TRUCK_CAP * x_det
det_model += v_det + l_det - u_det == TARGET
det_model.solve(pulp.PULP_CBC_CMD(msg=False))

print("\n=== 2. 传统确定性规划（按平均储量 290 万吨） ===")
print(f"传统方案购车数量: {int(pulp.value(x_det))} 辆")
print(f"纸面乐观预测收益: {pulp.value(det_model.objective):.2f} 万元（实际投入真实情景后期望收益仅 71.67 万元）")