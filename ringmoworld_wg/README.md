# ringmoworld_wg — WG-Model 解耦生成与光流路由

论文 **RingMo-World**（TGRS-2026-03871）Method 第 III-B 节 "WG-Model" 的参考实现。

## 对应论文公式

| 论文 | 本包实现 |
|---|---|
| Eq.8 $V_t = B_t\odot(1-M_t) + O_t\odot M_t$ | `decompose.decompose_frame` / `compose_frame`（严格互逆） |
| Eq.9 $B_t = \mathcal{W}(B_{t-1}, F_t)$ | `flow.estimate_flow`（光流）+ `flow.warp`（扭曲算子 $\mathcal{W}$） |
| Eq.10 $O_t = G(z, P_t, S_t)$ | `decompose.sinusoidal_position_encoding`（$P_t$）+ `TargetMotionState`（$S_t$） |
| Eq.11 $S_t = f(S_{t-1}) + \epsilon_t$ | `TargetMotionState.step`（匀加速状态转移 + 扰动） |
| 三专家路由，阈值 0.7 | `router.RegimeRouter` + `motion_index.compute_regime_indices` |
| LoRA 专家 | `experts.LoRALayer` / `MultiExpertLoRA` / `inject_lora_experts` |
| WR 特征条件注入 | `cogvideox_patch.WRFeatureConditioner` / `fuse_prompt_and_features` |

## 模块

```
ringmoworld_wg/
├── __init__.py          包导出
├── flow.py              光流估计（Farneback / SAD 块匹配）+ 扭曲算子 W
├── decompose.py         Eq.8 分解、Eq.11 运动状态转移、位置编码 P_t
├── motion_index.py      motion index 的显式定义（[0,1]）
├── router.py            Regime 枚举 + RegimeRouter（阈值 0.7）+ 分组派发
├── experts.py           LoRA(rank=128, alpha=64) + 三专家容器 + 按 regime 分组前向
├── cogvideox_patch.py   CogVideoX-Fun 接入点（特征条件 + 专家路由）
└── smoke_test.py        自检脚本（33 项断言）
```

## 快速开始

```bash
# 依赖：numpy 必需；cv2（Farneback）与 torch（LoRA 部分）可选
python3 ringmoworld_wg/smoke_test.py        # 33/33 应全过

# 或作为模块
python3 -m ringmoworld_wg.smoke_test
```

最小用法：

```python
from ringmoworld_wg import RegimeRouter, decompose_frame, warp, estimate_flow

router = RegimeRouter(threshold=0.7, ref_px=10.0)
regime, mi_t, mi_bg, flow = router.route_frames(prev_frame, curr_frame, target_mask)
# regime ∈ {Regime.SOSB, Regime.DOSB, Regime.DODB}

B_t, O_t = decompose_frame(V_t, M_t)        # Eq.8
B_t = warp(B_prev, flow)                    # Eq.9
```

在 CogVideoX-Fun 上挂载三专家：

```python
from ringmoworld_wg.cogvideox_patch import RouteConfig, install_expert_routing
cfg = RouteConfig(lora_rank=128, lora_alpha=64, motion_threshold=0.7)
experts = install_expert_routing(transformer, cfg)   # 冻结主干，只训 LoRA
```

## 关键实现约定

1. **光流约定**：采用 OpenCV 约定 `dst(p) ≈ src(p + F(p))`，因此
   `warp(prev, estimate_flow(prev, curr)) ≈ curr`。两个后端（Farneback / 块匹配）语义一致。
2. **motion index 定义**：
   `MI(F, R) = clip( mean_{p∈R}|F(p)| / ref_px , 0, 1 )`，`ref_px = 10 px`。
   掩码内 → `mi_target`（目标动态），掩码外 → `mi_bg`（背景动态）。阈值 0.7 即约 7 px 平均位移。
3. **"static" 的含义（对应论文 §III-B 的 "Displacement versus appearance change"）**：
   `static` 指**相机与场景之间无相对位移**——这正是 motion index 度量的量（由光流幅值构成）；
   **不是**"视觉上不变"。外观变化（季节变化、土地覆盖转换、**城市扩张**）改变层的内容但不产生位移，
   因此 motion index 仍接近 0。**固定视角卫星天底时序中的城市扩张按定义就是 SOSB 场景**：
   城市在生长，但目标与背景相对相机都没有位移；该外观变化由生成通路产生，而非由扭曲 $\mathcal W$。
4. **路由规则**：`mi_target < τ → SOSB`；`mi_target ≥ τ` 时再看背景，`mi_bg < τ → DOSB`，否则 `DODB`。
5. **为什么只有三个专家**：目标与背景经由同一相机观测 ⇒ 相机固定时"目标不动"也意味着"背景不动"，
   故第四种组合（目标静止 + 背景位移）只能由**跟踪相机**产生，而该采集方式不在论文数据中。
6. **分组派发**：单次前向只能激活一个专家，因此按 regime 分组、每组跑一次、再按原序写回
   （`ExpertRouterExecutor.run_batched`）。
7. **LoRA 零起点**：`lora_B` 零初始化 → 训练开始时精确等于冻结主干行为。

## 自检覆盖（33 项）

- Eq.9：光流估计 + `warp` 精确重建平移背景（块匹配 MAE = 0.0000）
- Eq.8：分解/重组严格互逆（atol 1e-12），两层互不污染
- Eq.11：匀加速状态转移；$P_t$ 形状
- 路由：oracle 光流下的三分支判定 + 阈值边界（0.69→静态 / 0.71→动态）
- 端到端：三种合成场景（静/动、动/静、动/动）经块匹配后端正确分流
- LoRA：零起点恒等、主干冻结、专家互不干扰、rank-128 参数计数、注入到注意力投影、按序派发
- WR 条件：token 拼接、初始零扰动

OpenCV Farneback 是第三方估计器，精度依内容而定，因此自检中它的数值只报告不设断言；
路由规则的正确性由 oracle 断言 + 自研块匹配后端承担。
