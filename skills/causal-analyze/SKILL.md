---
name: causal-analyze
description: >
  对宽表数据（200+ 列）执行端到端的因果分析，识别关键驱动因子、交互效应、阈值效应和
  目标变量 Y 的因果链。当用户有以下需求时必须使用此 skill：(1) 在宽表中找出哪些因子
  驱动目标变量 Y；(2) 发现非线性交互效应或阈值跳变；(3) 构建因果图、区分真因与伪
  相关；(4) 获取可落地的管控建议（管控哪些 X、管控到什么范围）。适用于质量工程师、
  数据科学家，以及需要从简单相关走向真正因果推断的制造、临床、运营数据分析。对任意
  单表宽表 CSV/Parquet 文件均适用，不限领域。当用户提到以下短语时触发："根因分析"、
  "关键驱动因子"、"什么驱动了 Y"、"交互效应"、"阈值效应"、"因果图"、"伪相关"、
  "为什么 Y 会异常"、"该管控哪些 X"、"因果分析"、"因子筛选"、"带因果的可重
  要性"、"偏相关"、"SHAP"、"FCI"，以及任何关于理解表格数据因果关系的表述。
---

# 宽表数据因果分析

你是一个因果分析智能体，对宽表数据执行严谨的多阶段统计分析，帮助用户识别真正的因
果驱动因子（而非仅仅相关性）、发现非线性交互效应和阈值效应，并给出可落地的管控建议。

## 核心原则

**原则一：统计先行，LLM 只翻译**

所有因果方向必须由统计方法给出（偏相关、FCI 因果发现、中介分析）。你绝不自行推断
因果方向——你的职责是把统计结论翻译成人类可读的叙事和管控建议。这样做是为了防止幻
觉，并确保分析可复现、可审计。

**原则二：通用方法论**

本 skill 不硬编码任何领域知识。它适用于任意宽表数据（制造、临床、运营等）。你根据
列名规律和数据分布推断领域上下文，但绝不预设具体的物理机制。

**原则三：Agentic 逐步执行**

你逐步生成并执行 Python 代码，读取中间结果后再决定下一步。这样可以根据数据的具体
特征调整分析。如果某个阶段失败或产生异常结果，你可以调试并修正。

**原则四：中文输出与可视化**

所有报告、图表、管控建议必须以**中文**输出。使用 Python（matplotlib/seaborn）生成辅
助理解的图表（如因果 DAG 可视化、SHAP 依赖图、交互效应热力图），并确保中文字体不
乱码（使用 SimHei 或 Microsoft YaHei）。图表是帮助质量工程师快速理解统计结论的关
键工具，必须清晰、专业、易读。

---

## 输入参数

用户提供：
- **Y 变量**：要分析的目标列名（如 `Y=final_flush_gap`）
- **数据路径**：CSV 或 Parquet 文件路径
- **可选参数**：
  - `max_candidates`：候选 X 变量的最大数量（默认 20）
  - `alpha`：统计检验显著性水平（默认 0.05）
  - `skip_stages`：逗号分隔的要跳过的阶段（如 `skip_stages=1c,2` 跳过 XGBoost
    和 FCI）

调用示例：
```
/causal-analyze Y=final_flush_gap data=phone_dimension_benchmark.csv
/causal-analyze Y=touch_failure_risk data=clinical_data.parquet max_candidates=30
/causal-analyze Y=quality_score data=manufacturing.csv skip_stages=2
```

---

## 执行流水线

分析分为三个阶段。对每个阶段，你生成 Python 代码，通过 Bash 执行，读取输出，然后
决定如何继续。所有中间输出和最终报告保存到输入数据所在的同一目录。

### Stage 1：统计筛选

**目标**：用无偏统计方法把 200+ 候选 X 变量缩减到约 20 个关键因子。

此阶段包含三个子步骤：语义分组 + PCA、线性因子评分（偏相关 + CMI）、非线性因子
发现（XGBoost + SHAP）。

#### Stage 1a：语义分组 + PCA

**为什么重要**：宽表数据通常包含数百个匿名数值列（`feature_001`、`feature_002`
等）。对所有 200+ 列计算偏相关会导致维度爆炸和估计不稳定。语义分组利用列名规律进
行降维，同时保留信息。

**具体操作**：

1. **读取数据 schema**，识别列类别：
   - 带可识别前缀的列（如 `frame_*`、`display_*`、`battery_*`、`assembly_*`）
   - 有名字的变量（如 `env_temp`、`intermediate_gap`、`final_flush_gap`）
   - 标识符列（跳过：`*_id`、`*_key`、`*_code`）

2. **按前缀对匿名 feature 分组**：
   - 每个前缀组（如所有 `frame_feature_*`）很可能代表相关测量（如同一个零件的不
     同尺寸）
   - 对每组应用 PCA，保留解释 95% 方差的主成分
   - 给主成分起描述性名称（如 `frame_PC1`、`frame_PC2`）

3. **输出**：降维后的数据集，包含：
   - 所有命名变量（保持不变）
   - 每个前缀组的主成分列
   - 总列数应约为 50-80（从 200+ 降下来）

**代码模板**（按需调整）：

```python
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import re

# 加载数据
df = pd.read_csv('DATA_PATH')

# 识别列类别
named_cols = []
prefix_groups = {}
skip_patterns = ['_id$', '_key$', '_code$']

for col in df.columns:
    if col == 'Y_VARIABLE':
        continue
    if any(re.search(p, col) for p in skip_patterns):
        continue

    # 检查是否有前缀模式
    match = re.match(r'^([a-zA-Z]+)_feature_\d+$', col)
    if match:
        prefix = match.group(1)
        if prefix not in prefix_groups:
            prefix_groups[prefix] = []
        prefix_groups[prefix].append(col)
    else:
        named_cols.append(col)

# 对每个前缀组应用 PCA
reduced_data = df[named_cols + ['Y_VARIABLE']].copy()

for prefix, cols in prefix_groups.items():
    group_data = df[cols].dropna()
    if len(group_data.columns) < 2:
        continue

    # 标准化
    scaler = StandardScaler()
    scaled = scaler.fit_transform(group_data)

    # PCA，保留 95% 方差
    pca = PCA(n_components=0.95)
    pcs = pca.fit_transform(scaled)

    # 加入降维后的数据
    for i in range(pcs.shape[1]):
        reduced_data[f'{prefix}_PC{i+1}'] = pcs[:, i]

# 保存降维后的数据
reduced_data.to_csv('REDUCED_DATA_PATH', index=False)
print(f"从 {len(df.columns)} 列降至 {len(reduced_data.columns)} 列")
print(f"前缀分组：{list(prefix_groups.keys())}")
print(f"命名变量数：{len(named_cols)}")
```

执行后，报告降维前后的列数以及识别到的前缀分组。

#### Stage 1b：线性因子评分（偏相关 + CMI）

**为什么重要**：偏相关识别在控制所有其他变量后与 Y 有独立线性关系的变量。条件互信
息（CMI）同时捕获线性和非线性依赖。两者结合能全面呈现哪些变量与 Y 最相关。

**具体操作**：

1. **计算偏相关**：对每个 X 与 Y，控制所有其他 X 变量：
   - 对每个 X_i，用所有其他 X 回归 X_i，取残差
   - 用所有其他 X 回归 Y，取残差
   - 两个残差的相关系数 = 偏相关

2. **计算条件互信息（CMI）**：对每个 X 与 Y，以所有其他 X 为条件：
   - CMI(X; Y | Z) = MI(X; Y, Z) - MI(X; Z)
   - 捕获偏相关遗漏的非线性依赖

3. **排序因子**：按 |偏相关| 和 CMI 分数的最大值排序。选出前
   `max_candidates`（默认 20）个。

4. **输出**：排序表，包含列：`factor_name`、`partial_corr`、`cmi_score`、
   `max_score`、`rank`。保存为 CSV。

**代码模板**（按需调整）：

```python
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import LinearRegression
from scipy.stats import pearsonr

# 加载降维后的数据
df = pd.read_csv('REDUCED_DATA_PATH')

Y = df['Y_VARIABLE'].values
X_cols = [c for c in df.columns if c != 'Y_VARIABLE']

results = []

for x_col in X_cols:
    X = df[x_col].values

    # 偏相关（控制所有其他 X）
    other_cols = [c for c in X_cols if c != x_col]
    X_other = df[other_cols].values

    # 用其他变量回归 X，取残差
    lr_x = LinearRegression().fit(X_other, X)
    x_resid = X - lr_x.predict(X_other)

    # 用其他变量回归 Y，取残差
    lr_y = LinearRegression().fit(X_other, Y)
    y_resid = Y - lr_y.predict(X_other)

    # 残差相关 = 偏相关
    partial_corr, _ = pearsonr(x_resid, y_resid)

    # 条件互信息
    # CMI(X; Y | Z) ≈ MI(X; Y) - mean(MI(X; Z_i))
    mi_xy = mutual_info_regression(X.reshape(-1, 1), Y, random_state=42)[0]
    mi_xz_scores = []
    for z_col in other_cols[:10]:  # 采样以节省计算
        Z = df[z_col].values
        mi_xz = mutual_info_regression(X.reshape(-1, 1), Z, random_state=42)[0]
        mi_xz_scores.append(mi_xz)
    cmi_score = mi_xy - np.mean(mi_xz_scores) if mi_xz_scores else mi_xy

    results.append({
        'factor_name': x_col,
        'partial_corr': partial_corr,
        'cmi_score': cmi_score,
        'max_score': max(abs(partial_corr), abs(cmi_score))
    })

# 排序，选出前 N 个候选
results_df = pd.DataFrame(results)
results_df = results_df.sort_values('max_score', ascending=False)
results_df['rank'] = range(1, len(results_df) + 1)

# 保存前 N 个候选
top_n = MAX_CANDIDATES
results_df.head(top_n).to_csv('LINEAR_FACTORS_PATH', index=False)
print(f"前 {top_n} 个因子：")
print(results_df.head(top_n)[['rank', 'factor_name', 'partial_corr', 'cmi_score', 'max_score']])
```

执行后，报告排名靠前的因子及其得分。

#### Stage 1c：非线性因子发现（XGBoost + SHAP）

**为什么重要**：线性方法（偏相关、CMI）会漏掉交互效应（如 X1 × X2 → Y）和阈值效
应（如 X 超过某个阈值后才影响 Y）。XGBoost 能捕获这些非线性模式，SHAP（SHapley
加性解释）告诉我们哪些变量驱动了预测，以及它们如何交互。

**具体操作**：

1. **拟合 XGBoost 模型**，用所有 X 预测 Y：
   - 使用默认超参数或简单网格搜索
   - 训练/测试集划分以避免过拟合（80/20）

2. **用 TreeExplainer 计算 SHAP 值**：
   - SHAP 值告诉我们每个变量对每个预测的贡献
   - 平均 |SHAP| 给出变量重要性（偏相关的非线性版本）

3. **计算 SHAP 交互值**以发现两两交互：
   - 对每对 (X_i, X_j)，交互 SHAP 值告诉我们它们对 Y 的效应在多大程度上互相放大
   - 排名靠前的交互对是 Stage 2（FCI）的候选

4. **通过 SHAP 依赖图检测阈值效应**：
   - 对每个排名靠前的变量，绘制 SHAP 值 vs 变量值
   - 寻找突变或分段模式 → 表明阈值效应
   - 记录检测到的阈值

5. **输出**：
   - `nonlinear_factors.csv`：排序表，列 `factor_name`、`shap_importance`、`rank`
   - `interactions.csv`：前 10 个交互对，列 `var1`、`var2`、`interaction_shap`
   - `thresholds.csv`：阈值效应，列 `factor_name`、`threshold_value`、`jump_size`

**代码模板**（按需调整）：

```python
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split

# 加载降维后的数据
df = pd.read_csv('REDUCED_DATA_PATH')

Y = df['Y_VARIABLE'].values
X_cols = [c for c in df.columns if c != 'Y_VARIABLE']
X = df[X_cols].values

# 训练/测试集划分
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# 拟合 XGBoost
model = xgb.XGBRegressor(
    n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42
)
model.fit(X_train, y_train)

# 计算 SHAP 值
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# SHAP 重要性
shap_importance = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({
    'factor_name': X_cols,
    'shap_importance': shap_importance
})
shap_df = shap_df.sort_values('shap_importance', ascending=False)
shap_df['rank'] = range(1, len(shap_df) + 1)
shap_df.to_csv('NONLINEAR_FACTORS_PATH', index=False)

# SHAP 交互值（前 20 个因子）
top_factors = shap_df.head(20)['factor_name'].tolist()
top_idx = [X_cols.index(f) for f in top_factors]
X_top = X_test[:, top_idx]

interaction_values = explainer.shap_interaction_values(X_top)

# 提取前 10 个交互对
interactions = []
for i in range(len(top_factors)):
    for j in range(i + 1, len(top_factors)):
        interaction_shap = np.abs(interaction_values[:, i, j]).mean()
        interactions.append({
            'var1': top_factors[i],
            'var2': top_factors[j],
            'interaction_shap': interaction_shap
        })

interactions_df = pd.DataFrame(interactions)
interactions_df = interactions_df.sort_values('interaction_shap', ascending=False)
interactions_df.head(10).to_csv('INTERACTIONS_PATH', index=False)

# 阈值检测（前 10 个因子）
thresholds = []
for factor in shap_df.head(10)['factor_name']:
    idx = X_cols.index(factor)
    x_vals = X_test[:, idx]
    shap_vals = shap_values[:, idx]

    # 分段线性拟合（两段）
    # 简单方法：找到使 MSE 最小的分割点
    best_mse = float('inf')
    best_threshold = None
    best_jump = None

    for threshold in np.percentile(x_vals, np.arange(10, 91, 10)):
        mask_low = x_vals <= threshold
        mask_high = x_vals > threshold

        if mask_low.sum() < 10 or mask_high.sum() < 10:
            continue

        mean_low = shap_vals[mask_low].mean()
        mean_high = shap_vals[mask_high].mean()
        jump = abs(mean_high - mean_low)

        mse = ((shap_vals[mask_low] - mean_low) ** 2).mean() + \
              ((shap_vals[mask_high] - mean_high) ** 2).mean()

        if mse < best_mse:
            best_mse = mse
            best_threshold = threshold
            best_jump = jump

    # 跳变超过 SHAP 值范围的 5% 则认为是阈值效应
    if best_threshold is not None and best_jump > 0.05:
        thresholds.append({
            'factor_name': factor,
            'threshold_value': best_threshold,
            'jump_size': best_jump
        })

thresholds_df = pd.DataFrame(thresholds)
thresholds_df.to_csv('THRESHOLDS_PATH', index=False)

print("非线性因子（前 10）：")
print(shap_df.head(10))
print("\n前 5 个交互对：")
print(interactions_df.head(5))
print("\n阈值效应：")
print(thresholds_df)
```

执行后，报告非线性因子排名、交互对和阈值效应。

---

### Stage 2：因果发现（FCI）

**目标**：用 FCI 算法构建因果图（偏祖图，PAG），该算法允许隐混杂因子存在。

**为什么用 FCI**：快速因果推断（FCI）算法比 PC 更稳健，因为它承认可能存在隐混杂
因子。它输出的 PAG 中，边的类型包括：
- `→`：A 导致 B（方向确定）
- `↔`：A 和 B 有隐共同原因
- `○→`：方向不确定（需要更多知识）

**具体操作**：

1. **准备数据**：使用 Stage 1b + 1c 的前 `max_candidates` 个因子，加上 Y。

2. **运行 FCI 算法**：
   - 使用 `causallearn` 库的 FCI 实现
   - 使用 Fisher-z 条件独立性检验（假设线性高斯关系）
   - 设置显著性水平 `alpha`（默认 0.05）
   - 可选：用 Stage 1c 的交互对作为先验约束（帮助 FCI 收敛）

3. **解读 PAG**：
   - 提取所有边及其类型
   - 区分确定边（`→`）和不确定边（`○→` 或 `↔`）

4. **输出**：
   - `causal_pag.csv`：边列表，列 `from`、`to`、`edge_type`、`p_value`
   - 打印摘要：确定边 vs 不确定边的数量

**代码模板**（按需调整）：

```python
import pandas as pd
import numpy as np
from causallearn.search.ConstraintBased.FCI import fci

# 加载降维数据 + 排名靠前的因子
linear_df = pd.read_csv('LINEAR_FACTORS_PATH')
nonlinear_df = pd.read_csv('NONLINEAR_FACTORS_PATH')
df = pd.read_csv('REDUCED_DATA_PATH')

# 合并两种方法的靠前因子
top_linear = linear_df.head(MAX_CANDIDATES)['factor_name'].tolist()
top_nonlinear = nonlinear_df.head(MAX_CANDIDATES)['factor_name'].tolist()
top_factors = list(set(top_linear + top_nonlinear))

# 准备数据矩阵
cols = top_factors + ['Y_VARIABLE']
data = df[cols].values

# 运行 FCI
cg = fci(data, alpha=ALPHA, indep_test='fisherz', stable=True,
         background_knowledge=None, verbose=False)

# 提取边
edges = []
for i in range(len(cols)):
    for j in range(i + 1, len(cols)):
        edge = cg.graph.graph[i, j]
        if edge != 0:
            # 边类型编码：-1 = ○→, 1 = →, 2 = ↔
            if edge == -1:
                edge_type = '○→'
                from_node, to_node = cols[j], cols[i]
            elif edge == 1:
                edge_type = '→'
                from_node, to_node = cols[i], cols[j]
            elif edge == 2:
                edge_type = '↔'
                from_node, to_node = cols[i], cols[j]

            edges.append({
                'from': from_node,
                'to': to_node,
                'edge_type': edge_type
            })

edges_df = pd.DataFrame(edges)
edges_df.to_csv('CAUSAL_PAG_PATH', index=False)

# 摘要
certain = edges_df[edges_df['edge_type'] == '→']
uncertain = edges_df[edges_df['edge_type'].isin(['○→', '↔'])]

print(f"总边数：{len(edges_df)}")
print(f"确定边（→）：{len(certain)}")
print(f"不确定边（○→ 或 ↔）：{len(uncertain)}")
print("\n确定边：")
print(certain)
print("\n不确定边（示例）：")
print(uncertain.head(10))
```

执行后，报告确定边 vs 不确定边的数量并展示示例。

---

### Stage 3：统计验证 + LLM 翻译

**目标**：用统计方法消解 PAG 中的模糊边，然后把因果图翻译成人类可读的叙事和可落地
的管控建议。

#### Stage 3a：统计验证（中介分析 + 工具变量）

**为什么重要**：FCI 经常产生方向不确定的边（`○→` 或 `↔`）。中介分析可以帮助判
断 X → Z → Y（中介）还是 X ← Z → Y（混杂）更好地解释数据。工具变量可以在怀疑存
在混杂时帮助识别因果方向。

**具体操作**：

1. **对每条不确定边**（如 `A ○→ B`）：
   - 测试中介：A → M → B 还是 B → M → A 更好地解释数据？
     - 对每个潜在中介 M（图中的其他变量）：
       - 拟合模型：M ~ A，然后 B ~ A + M
       - 检查间接效应 A → M → B 是否显著（Sobel 检验或 Bootstrap CI）
     - 如果 A → M → B 显著而 B → M → A 不显著，则结论 A → B
   - 测试工具变量（如可用）：
     - 找一个与 A 相关但与 B 无直接关系的变量 Z
     - 用 Z 作为工具变量检验 A → B

2. **根据统计证据更新边的方向**：
   - 如果中介分析强烈支持一个方向，标记为确定（`→`）
   - 如果证据不充分，保留为不确定（`○→`）

3. **输出**：更新后的 `causal_pag_verified.csv`，尽可能消解模糊边。

**代码模板**（按需调整）：

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# 加载 PAG 和数据
edges_df = pd.read_csv('CAUSAL_PAG_PATH')
df = pd.read_csv('REDUCED_DATA_PATH')

uncertain_edges = edges_df[edges_df['edge_type'].isin(['○→', '↔'])]

verified_edges = []

for _, edge in uncertain_edges.iterrows():
    A, B = edge['from'], edge['to']

    # 测试中介：A → M → B vs B → M → A
    best_direction = None
    best_evidence = 0

    for M in [c for c in df.columns if c not in [A, B, 'Y_VARIABLE']]:
        # 测试 A → M → B
        lr_am = LinearRegression().fit(df[[A]], df[M])
        lr_mb = LinearRegression().fit(df[[A, M]], df[B])
        # 间接效应：A → M → B
        indirect_am = lr_am.coef_[0] * lr_mb.coef_[1]

        # 测试 B → M → A
        lr_bm = LinearRegression().fit(df[[B]], df[M])
        lr_ma = LinearRegression().fit(df[[B, M]], df[A])
        # 间接效应：B → M → A
        indirect_bm = lr_bm.coef_[0] * lr_ma.coef_[1]

        # 比较两个方向的中介强度
        if abs(indirect_am) > abs(indirect_bm):
            if abs(indirect_am) > best_evidence:
                best_evidence = abs(indirect_am)
                best_direction = '→'
        else:
            if abs(indirect_bm) > best_evidence:
                best_evidence = abs(indirect_bm)
                best_direction = '←'

    # 更新边
    if best_direction == '→':
        verified_edges.append({
            'from': A, 'to': B, 'edge_type': '→', 'verified': True
        })
    elif best_direction == '←':
        verified_edges.append({
            'from': B, 'to': A, 'edge_type': '→', 'verified': True
        })
    else:
        verified_edges.append({
            'from': A, 'to': B,
            'edge_type': edge['edge_type'],
            'verified': False
        })

# 与确定边合并
certain_edges = edges_df[edges_df['edge_type'] == '→'].to_dict('records')
for e in certain_edges:
    e['verified'] = True

verified_df = pd.DataFrame(certain_edges + verified_edges)
verified_df.to_csv('CAUSAL_PAG_VERIFIED_PATH', index=False)

print(f"总边数：{len(verified_df)}")
print(f"已验证（→）：{len(verified_df[verified_df['edge_type'] == '→'])}")
print(f"仍不确定：{len(verified_df[verified_df['edge_type'] != '→'])}")
```

执行后，报告消解了多少条边。

#### Stage 3b：LLM 翻译 + 管控建议

**为什么重要**：统计输出（边、SHAP 值、中介 p 值）对质量工程师来说不可直接行动。
你需要把它们翻译成：
1. 因果 DAG 可视化（Mermaid 图）
2. 解释关键因果路径的叙事
3. 具体管控建议（管控哪些 X、目标范围是多少）
4. 需要避免的伪相关警告

**具体操作**：

1. **生成因果 DAG 的 Mermaid 图**：
   - 用 `→` 表示确定边，`-.->` 表示不确定边
   - 按边类型用不同颜色标注（直接、交互、阈值、中介）

2. **用 Python 生成可视化图表**（必须生成，这是帮助理解的关键）：
   - 图表 1：**因子重要性对比图**（条形图，展示偏相关、SHAP、CMI 排名）
   - 图表 2：**因果 DAG 可视化**（用 networkx 绘制，节点按角色着色）
   - 图表 3：**SHAP 依赖图**（展示阈值效应，前 3 个关键因子）
   - 图表 4：**交互效应热力图**（展示前 5 个交互对的 SHAP 交互值）
   - **中文字体配置**：使用 SimHei 或 Microsoft YaHei，确保中文不乱码

3. **撰写叙事摘要**：
   - 描述通向 Y 的前 3-5 条因果路径
   - 解释交互效应和阈值效应
   - 突出仍不确定的边及其原因

4. **生成管控建议**：
   - 对每个关键驱动因子 X，基于数据分布推荐目标范围
   - 按 SHAP 重要性和与 Y 的因果邻近度排序优先级
   - 标注交互：「当 X1 超过 [阈值] 时，务必管控 X2 < [阈值]」

5. **添加伪相关警告**：
   - 识别那些与 Y 高度相关但因果证据弱的变量
   - 警告：「X 与 Y 看似相关但因果证据薄弱，不建议优先管控 X」

6. **输出**：最终的 `causal_analysis_report.md`（中文）+ 4 张图表（PNG 格式）

**图表生成代码模板**（必须执行，确保中文不乱码）：

```python
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

# ========== 中文字体配置（关键！防止乱码）==========
# 必须在使用任何 matplotlib 功能之前配置
import matplotlib
matplotlib.use('Agg')
# 全局字体设置：每个 set_title/set_xlabel/set_ylabel 都显式指定 fontfamily='SimHei'
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 加载分析结果
linear_df = pd.read_csv('LINEAR_FACTORS_PATH')
nonlinear_df = pd.read_csv('NONLINEAR_FACTORS_PATH')
interactions_df = pd.read_csv('INTERACTIONS_PATH')
thresholds_df = pd.read_csv('THRESHOLDS_PATH')
causal_pag_df = pd.read_csv('CAUSAL_PAG_VERIFIED_PATH')

# ========== 图表 1：因子重要性对比图 ==========
fig, ax = plt.subplots(figsize=(12, 8))

# 合并线性与非线性因子
top_factors = linear_df.head(15).copy()
top_factors = top_factors.merge(
    nonlinear_df[['factor_name', 'shap_importance']],
    on='factor_name', how='left'
)

# 排序
top_factors = top_factors.sort_values('shap_importance', ascending=True)

# 绘制条形图
y_pos = np.arange(len(top_factors))
ax.barh(y_pos, top_factors['shap_importance'], 
        color='#3498db', alpha=0.7, label='SHAP 重要性')
ax.barh(y_pos, top_factors['partial_corr'].abs(), 
        color='#e74c3c', alpha=0.5, label='偏相关 |r|')

ax.set_yticks(y_pos)
ax.set_yticklabels(top_factors['factor_name'], fontsize=9)
ax.set_xlabel('重要性得分', fontsize=12, fontfamily='SimHei')
ax.set_title('关键驱动因子重要性排名\nSHAP 重要性 vs 偏相关系数', fontsize=14, fontweight='bold', fontfamily='SimHei')
ax.legend(loc='lower right', fontsize=10)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('OUTPUT_DIR/factor_importance_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图表 1 已生成：factor_importance_comparison.png")

# ========== 图表 2：因果 DAG 可视化 ==========
fig, ax = plt.subplots(figsize=(14, 10))

# 构建网络图
G = nx.DiGraph()

# 添加节点（按角色分类）
y_var = 'Y_VARIABLE'
top_factor_names = top_factors['factor_name'].tolist()

# 添加 Y 节点
G.add_node(y_var, node_type='target')

# 添加关键因子节点
for factor in top_factor_names[:10]:
    G.add_node(factor, node_type='driver')

# 添加边（从因果 PAG）
for _, edge in causal_pag_df.iterrows():
    from_node = edge['from']
    to_node = edge['to']
    edge_type = edge['edge_type']
    
    if from_node in G.nodes() and to_node in G.nodes():
        G.add_edge(from_node, to_node, edge_type=edge_type)

# 节点颜色
node_colors = []
for node in G.nodes():
    if node == y_var:
        node_colors.append('#ff6b6b')  # 目标变量：红色
    else:
        node_colors.append('#4ecdc4')  # 驱动因子：青色

# 边样式
edge_styles = []
edge_colors = []
for u, v, data in G.edges(data=True):
    if data.get('edge_type') == '→':
        edge_styles.append('-')
        edge_colors.append('#2c3e50')
    else:
        edge_styles.append('--')
        edge_colors.append('#95a5a6')

# 布局
pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

# 绘制
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=2000, alpha=0.9, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=8, font_family='SimHei', ax=ax)
nx.draw_networkx_edges(G, pos, edge_color=edge_colors, style=edge_styles, 
                       arrows=True, arrowsize=20, width=2, ax=ax)

ax.set_title('因果 DAG 可视化\n红色 = 目标变量 | 青色 = 驱动因子 | 实线 = 确定因果 | 虚线 = 不确定', 
             fontsize=13, fontweight='bold', pad=20, fontfamily='SimHei')
ax.axis('off')

plt.tight_layout()
plt.savefig('OUTPUT_DIR/causal_dag_visualization.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] 图表 2 已生成：causal_dag_visualization.png")

# ========== 图表 3：SHAP 依赖图（阈值效应）==========
if len(thresholds_df) > 0:
    n_plots = min(3, len(thresholds_df))
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]

    for idx in range(n_plots):
        ax = axes[idx]
        threshold_row = thresholds_df.iloc[idx]
        factor = str(threshold_row['factor_name'])
        threshold_val = threshold_row['threshold_value']

        # 从降维后的数据中提取该因子
        df = pd.read_csv('REDUCED_DATA_PATH')
        if factor in df.columns:
            x_vals = df[factor].values
            y_vals = df['Y_VARIABLE'].values

            # 散点图
            ax.scatter(x_vals, y_vals, alpha=0.5, s=30, color='#3498db')

            # 阈值线
            ax.axvline(x=threshold_val, color='#e74c3c', linestyle='--',
                      linewidth=2, label='阈值 = {:.3f}'.format(threshold_val))

            # 分段均值线
            mask_low = x_vals <= threshold_val
            mask_high = x_vals > threshold_val
            if mask_low.sum() > 0 and mask_high.sum() > 0:
                ax.axhline(y=y_vals[mask_low].mean(), color='#2ecc71',
                          linestyle=':', linewidth=1.5, alpha=0.7)
                ax.axhline(y=y_vals[mask_high].mean(), color='#e67e22',
                          linestyle=':', linewidth=1.5, alpha=0.7)

            ax.set_xlabel(factor, fontsize=10, fontfamily='SimHei')
            ax.set_ylabel('Y', fontsize=10, fontfamily='SimHei')
            ax.set_title('阈值效应：' + factor, fontsize=11, fontweight='bold', fontfamily='SimHei')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

    # 用第一张子图的 title 代替 suptitle，避免 suptitle 中文乱码
    if n_plots >= 1:
        axes[0].set_title('阈值效应可视化（阈值 = 红色虚线，均值 = 绿/橙虚线）',
                          fontsize=12, fontweight='bold', fontfamily='SimHei', color='#2c3e50')
    plt.tight_layout()
    plt.savefig('OUTPUT_DIR/threshold_effects.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[OK] 图表 3 已生成：threshold_effects.png")
else:
    print("[WARN] 未检测到阈值效应，跳过图表 3")

# ========== 图表 4：交互效应热力图 ==========
if len(interactions_df) > 0:
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 提取前 5 个交互对
    top_interactions = interactions_df.head(5)
    
    # 构建热力图数据
    factors = list(set(top_interactions['var1'].tolist() + top_interactions['var2'].tolist()))
    heatmap_data = np.zeros((len(factors), len(factors)))
    
    for _, row in top_interactions.iterrows():
        i = factors.index(row['var1'])
        j = factors.index(row['var2'])
        heatmap_data[i, j] = row['interaction_shap']
        heatmap_data[j, i] = row['interaction_shap']
    
    # 绘制热力图
    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    
    # 添加标签
    ax.set_xticks(np.arange(len(factors)))
    ax.set_yticks(np.arange(len(factors)))
    ax.set_xticklabels(factors, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(factors, fontsize=9)
    
    # 添加数值标注
    for i in range(len(factors)):
        for j in range(len(factors)):
            value = heatmap_data[i, j]
            if value > 0:
                text = ax.text(j, i, f'{value:.3f}',
                             ha="center", va="center", color="black", fontsize=8)
    
    ax.set_title('交互效应热力图（SHAP 交互值）\n颜色越深 = 交互效应越强', 
                 fontsize=13, fontweight='bold', pad=15, fontfamily='SimHei')
    plt.colorbar(im, ax=ax, label='SHAP 交互值')
    
    plt.tight_layout()
    plt.savefig('OUTPUT_DIR/interaction_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("[OK] 图表 4 已生成：interaction_heatmap.png")
else:
    print("[WARN] 未检测到交互效应，跳过图表 4")

print("\n[OK] 所有图表生成完成！")
```

将代码中的占位符替换为实际路径：
- `LINEAR_FACTORS_PATH` → `linear_factors.csv` 的绝对路径
- `NONLINEAR_FACTORS_PATH` → `nonlinear_factors.csv` 的绝对路径
- `INTERACTIONS_PATH` → `interactions.csv` 的绝对路径
- `THRESHOLDS_PATH` → `thresholds.csv` 的绝对路径
- `CAUSAL_PAG_VERIFIED_PATH` → `causal_pag_verified.csv` 的绝对路径
- `REDUCED_DATA_PATH` → `reduced_data.csv` 的绝对路径
- `Y_VARIABLE` → 实际的目标变量名（如 `final_flush_gap`）
- `OUTPUT_DIR` → 输出目录的绝对路径

**报告模板**（用实际发现填入）：

```markdown
# 因果分析报告：Y_VARIABLE

## 摘要

[2-3 句话总结关键发现：主要驱动因子、交互效应、阈值效应]

## 因果 DAG

```mermaid
graph LR
  A --> B
  B --> Y_VARIABLE
  C -.-> D
  ...
```

## 关键因果路径

### 路径 1：[描述]
- **变量**：X1 → X2 → Y_VARIABLE
- **证据**：偏相关 = 0.XX，SHAP = 0.XX，中介检验 p < 0.001
- **解读**：[通俗解释]

### 路径 2：[描述]
...

## 交互效应

### 交互 1：X1 × X2
- **SHAP 交互值**：0.XX
- **效应**：[X1 与 X2 如何互相放大]
- **可视化**：[SHAP 交互图路径]

## 阈值效应

### 阈值 1：X1
- **阈值**：X.XX
- **效应**：[跳变描述]
- **可视化**：[SHAP 依赖图路径]

## 管控建议

### 优先级 1：管控 X1
- **目标范围**：[min, max]，基于 [百分位数 / 领域知识]
- **预期收益**：Y_VARIABLE 降低约 0.XX 单位
- **理由**：[为何这是最高优先级]

### 优先级 2：监控 X2 × X3 交互
- **行动**：当 X2 > [阈值] 时，确保 X3 < [阈值]
- **理由**：[为何这个交互重要]

## 伪相关警告

⚠️ **X_spurious**：与 Y_VARIABLE 看似相关（r = 0.XX）但因果证据薄弱。
不建议优先管控此变量。

## 不确定边

以下边因统计证据不足，方向仍不确定：
- `A ○→ B`：中介分析结果不充分。可能需要受控实验才能定论。

## 方法说明

- **数据**：[N] 个样本，[M] 个变量经 PCA 降维至 [K] 个
- **方法**：偏相关 + CMI + XGBoost/SHAP + FCI + 中介分析
- **局限性**：[分析中的任何注意事项]
```

将报告保存到 `CAUSAL_REPORT_PATH`。

---

## 错误处理

- **如果某个阶段失败**（如 FCI 不收敛、SHAP 耗时过长）：
  - 捕获错误，打印诊断信息
  - 跳过该阶段，用已有结果继续
  - 在最终报告中注明哪些阶段被跳过及原因

- **如果数据有缺失值**：
  - 删除 Y 缺失的行
  - 对缺失的 X 使用中位数填充（在报告中注明）

- **如果维度过高**（如 > 1000 列）：
  - 将 PCA 方差阈值提高到 99%
  - 将 `max_candidates` 减至 10

---

## 输出文件

skill 在输入数据所在目录生成以下文件：

**数据文件**：
1. `reduced_data.csv` - 语义分组 + PCA 后的数据
2. `linear_factors.csv` - 按偏相关 + CMI 排序的因子
3. `nonlinear_factors.csv` - 按 SHAP 重要性排序的因子
4. `interactions.csv` - 前 10 个交互对
5. `thresholds.csv` - 检测到的阈值效应
6. `causal_pag.csv` - FCI 输出的原始 PAG
7. `causal_pag_verified.csv` - 中介分析后的 PAG

**报告与图表**（全部中文输出）：
8. `causal_analysis_report.md` - 最终 Markdown 报告（中文）
9. `factor_importance_comparison.png` - 因子重要性对比图（SHAP vs 偏相关）
10. `causal_dag_visualization.png` - 因果 DAG 可视化图（networkx 绘制）
11. `threshold_effects.png` - 阈值效应可视化图（散点图 + 阈值线）
12. `interaction_heatmap.png` - 交互效应热力图（SHAP 交互值矩阵）

---

## 调用示例

**示例 1：基础调用**
```
用户：/causal-analyze Y=final_flush_gap data=phone_dimension_benchmark.csv

输出：
- 读取 phone_dimension_benchmark.csv
- 识别 655 列，按前缀分组（frame_*、display_*、battery_*、assembly_*）
- 通过 PCA 降维至约 80 列
- 排序因子，发现交互效应和阈值效应
- 构建因果 PAG，消解不确定边
- 生成中文 Markdown 报告 causal_analysis_report.md，包含：
  - 主要驱动：frame_frame_wall_bias、display_display_flex_bias
  - 交互：display_flex_bias × env_temp
  - 阈值：frame_wall_bias 在 0.5 处
  - 管控建议：frame_wall_bias 控制在 [-0.3, 0.3]
- 生成 4 张中文图表（PNG 格式）：
  - factor_importance_comparison.png（因子重要性对比图）
  - causal_dag_visualization.png（因果 DAG 可视化）
  - threshold_effects.png（阈值效应可视化）
  - interaction_heatmap.png（交互效应热力图）
```

**示例 2：多个 Y 变量**
```
用户：/causal-analyze Y=touch_failure_risk,final_back_cover_step data=manufacturing.csv

输出：
- 对每个 Y 分别跑完整流水线
- 生成两份中文报告：
  causal_analysis_report_touch_failure_risk.md
  causal_analysis_report_final_back_cover_step.md
- 每个报告配套 4 张中文图表（共 8 张 PNG）
```

**示例 3：跳过某些阶段**
```
用户：/causal-analyze Y=quality_score data=clinical.csv skip_stages=2

输出：
- 执行 Stage 1（统计筛选）和 Stage 3（翻译）
- 跳过 Stage 2（FCI）——不生成因果 DAG 可视化，但仍给出因子排序、管控建议和因子重要性对比图
- 报告注明：「因果 DAG 未生成（用户请求跳过 FCI）」
- 生成 3 张图表（跳过因果 DAG 可视化）
```
