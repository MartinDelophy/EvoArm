# MuJoCo 3D Grasp Dashboard

基于 MuJoCo 物理引擎的具身智能抓取仿真平台，用于研究机器人操作、运动规划和智能体与环境交互。

<p align="center">
  <img src="https://img.shields.io/badge/MuJoCo-Physics%20Engine-blue" alt="MuJoCo">
  <img src="https://img.shields.io/badge/Streamlit-UI-green" alt="Streamlit">
  <img src="https://img.shields.io/badge/Python-3.8+-yellow" alt="Python">
</p>

---

## 项目简介

本项目是一个交互式的机器人抓取仿真系统，通过 MuJoCo 物理引擎模拟真实的机械臂操作环境。系统采用 **Franka Emika Panda** 风格的 2 自由度机械臂，配合平行夹爪，在桌面上执行目标物体的抓取任务。

### 界面预览

<p align="center">
  <img src="assets/init.png" alt="初始状态" width="45%">
  <img src="assets/grab.png" alt="抓取状态" width="45%">
</p>
<p align="center">
  <em>左图：初始状态 | 右图：抓取成功状态</em>
</p>

### 核心特性

- **物理仿真**: 基于 MuJoCo 的高精度刚体动力学模拟
- **逆运动学**: 解析法求解 2D 平面机械臂的关节角度
- **状态机控制**: 分阶段抓取策略（接近 → 下降 → 夹取 → 提升）
- **3D 可视化**: 实时渲染仿真过程，支持多角度观察
- **交互界面**: Streamlit 构建的直观控制面板

---

## 具身智能研究价值

### 什么是具身智能？

具身智能（Embodied AI）强调智能体通过**身体与环境的交互**来学习和理解世界，而非仅依赖抽象符号处理。本项目正是这一理念的具体实践：

| 研究方向 | 本项目体现 |
|---------|-----------|
| **感知-动作闭环** | 视觉感知目标位置 → 运动规划 → 执行抓取 |
| **物理交互学习** | 接触力、摩擦力、惯性等物理属性的真实模拟 |
| **运动技能习得** | 从简单的关节控制到复杂的抓取策略 |
| **泛化能力** | 随机目标位置测试策略的鲁棒性 |

### 可扩展的研究方向

1. **强化学习 (RL)**
   - 将当前的状态机策略替换为 RL 智能体
   - 设计奖励函数：接近奖励 + 抓取成功奖励 + 提升奖励
   - 尝试算法：PPO、SAC、DQN

2. **模仿学习 (Imitation Learning)**
   - 记录人类演示的抓取轨迹
   - 使用行为克隆 (Behavior Cloning) 训练策略

3. **Sim-to-Real 迁移**
   - 在仿真中训练，部署到真实 Franka 机械臂
   - 域随机化 (Domain Randomization) 提高泛化性

4. **多模态感知**
   - 添加摄像头传感器获取 RGB-D 图像
   - 融合视觉和本体感觉信息

5. **灵巧操作**
   - 升级为多自由度机械臂
   - 实现更复杂的操作任务（堆叠、装配等）

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    MuJoCo 3D Grasp Dashboard                 │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │   Streamlit  │    │    MuJoCo    │    │   Matplotlib │  │
│  │    UI 层     │◄──►│   物理引擎   │◄──►│   3D 渲染    │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│         │                   │                   │           │
│         ▼                   ▼                   ▼           │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              抓取控制逻辑 (状态机)                     │  │
│  │  REACH → DESCEND → GRASP → LIFT                     │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 机械臂模型

- **自由度**: 2 个旋转关节 + 2 个平移关节（夹爪）
- **臂长**: L1=0.4m, L2=0.3m
- **工作空间**: 桌面抓取区域
- **夹爪**: 平行夹爪，最大开口 0.08m

### 抓取策略

系统采用分阶段的状态机控制：

```python
# Phase 1: REACH - 接近目标上方
if dist > 0.12:
    move_to(tx, tz + 0.10)  # 目标上方 10cm
    open_gripper()

# Phase 2: DESCEND - 下降接近
elif dist > 0.05:
    move_to(tx, tz)  # 下降到目标位置
    open_gripper()

# Phase 3: GRASP - 夹取
else:
    hold_position()
    close_gripper()  # 闭合夹爪
    if grip_stable:
        phase = "LIFT"

# Phase 4: LIFT - 提升
lift_step += 1
move_to(tx, tz + 0.003 * lift_step)  # 缓慢提升
```

---

## 快速开始

### 环境要求

- Python 3.8+
- MuJoCo 3.x

### 安装依赖

```bash
pip install mujoco streamlit numpy matplotlib pillow
```

### 运行项目

```bash
streamlit run app.py
```

然后在浏览器中打开 `http://localhost:8501`

---

## 使用指南

### 控制面板

| 参数 | 说明 | 范围 |
|-----|------|-----|
| 仿真步数 | 单次抓取的总步数 | 30-300 |
| 步间延迟 | 每步的延迟时间（毫秒） | 10-200 |
| 方位角 | 相机水平旋转角度 | 0-360° |
| 俯仰角 | 相机垂直倾斜角度 | 5-80° |

### 操作流程

1. **随机化目标**: 点击按钮在桌面上随机放置目标物体
2. **调整视角**: 使用滑块设置最佳观察角度
3. **执行抓取**: 点击 "Execute Grasp" 开始仿真
4. **观察结果**: 查看 3D 场景、系统日志和距离曲线

### 成功判定

抓取成功的标准：物体被抬离桌面超过 3cm。

---

## 文件结构

```
mujoco/
├── app.py          # 主程序：UI + 仿真逻辑
├── README.md       # 项目说明
└── requirements.txt # 依赖列表（可选）
```

---

## 技术细节

### 逆运动学求解

对于 2 自由度平面机械臂，使用几何法求解：

```python
def inverse_kinematics(tx, tz):
    rx = tx
    rz = tz - BASE_Z
    d = sqrt(rx² + rz²)
    
    # 余弦定理求关节2角度
    cos_q2 = (d² - L1² - L2²) / (2 * L1 * L2)
    q2 = arccos(cos_q2)
    
    # 三角函数求关节1角度
    k1 = L1 + L2 * cos(q2)
    k2 = L2 * sin(q2)
    q1 = atan2(rx, rz) - atan2(k2, k1)
    
    return q1, q2
```

### 物理参数

| 参数 | 值 | 说明 |
|-----|---|-----|
| 时间步长 | 0.002s | 仿真精度 |
| 重力 | 9.81 m/s² | 向下 |
| 关节阻尼 | 5-8 N·m·s/rad | 稳定性控制 |
| 摩擦系数 | 1.5/0.5/0.01 | 切向/扭转/滚动 |

---

## 未来改进

- [ ] 添加强化学习训练框架
- [ ] 支持更多类型的物体（球体、圆柱体）
- [ ] 实现视觉感知模块
- [ ] 添加力/触觉反馈
- [ ] 支持多物体场景
- [ ] 集成 ROS2 接口

---

## 参考资料

- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [Franka Emika Panda](https://www.franka.de/)
- [Embodied AI Survey](https://arxiv.org/abs/2210.01999)

---

## 许可证

MIT License

---

<p align="center">
  Made with for Embodied AI Research
</p>
