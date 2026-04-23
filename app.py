import os
os.environ["MUJOCO_GL"] = "disable"

import streamlit as st
import mujoco
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import time
import io
from PIL import Image

st.set_page_config(page_title="MuJoCo LLM Grasp", page_icon="🤖", layout="wide", initial_sidebar_state="expanded")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.main .block-container { padding-top: 2rem; padding-bottom: 2rem; }
.hero-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1.5rem; color: white;
}
.hero-header h1 { font-size: 2rem; font-weight: 700; margin: 0 0 0.3rem 0; }
.hero-header p { font-size: 0.95rem; opacity: 0.75; margin: 0; }
.metric-card {
    background: linear-gradient(145deg, #1a1a2e, #16213e);
    border: 1px solid rgba(255,255,255,0.06); border-radius: 14px;
    padding: 1.2rem 1.4rem; text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 8px 25px rgba(0,0,0,0.3); }
.metric-label { font-size: 0.78rem; color: #8892b0; text-transform: uppercase; letter-spacing: 1.2px; font-weight: 600; margin-bottom: 0.5rem; }
.metric-value { font-size: 1.8rem; font-weight: 700; background: linear-gradient(90deg, #64ffda, #48bfe3); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-value.orange { background: linear-gradient(90deg, #f77f00, #fcbf49); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-value.pink { background: linear-gradient(90deg, #e56b6f, #e88d67); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.metric-value.blue { background: linear-gradient(90deg, #4895ef, #4cc9f0); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.panel { background: #0d1117; border: 1px solid rgba(255,255,255,0.06); border-radius: 14px; padding: 1.5rem; margin-bottom: 1rem; }
.panel-title { font-size: 0.85rem; color: #8892b0; text-transform: uppercase; letter-spacing: 1px; font-weight: 600; margin-bottom: 1rem; padding-bottom: 0.6rem; border-bottom: 1px solid rgba(255,255,255,0.06); }
section[data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid rgba(255,255,255,0.06); }
.stProgress > div > div > div > div { background: linear-gradient(90deg, #64ffda, #48bfe3); border-radius: 10px; }
.stButton > button[kind="primary"] { background: linear-gradient(135deg, #4895ef, #4361ee); border: none; border-radius: 10px; padding: 0.6rem 1.5rem; font-weight: 600; }
.stButton > button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 5px 20px rgba(72,149,239,0.4); }
[data-testid="stMetric"] { display: none; }
</style>
"""

L1, L2 = 0.4, 0.3
BASE_Z = 0.45

FRANKA_XML = f"""
<mujoco model="franka_grasp">
  <compiler coordinate="local" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <geom condim="4" friction="1.5 0.5 0.01" solref="0.01 1"/>
    <joint damping="5"/>
  </default>

  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.01" rgba="0.25 0.28 0.3 1"/>

    <!-- 桌子 (桌面 z=0.22) -->
    <body name="table" pos="0.25 0 0.2">
      <geom type="box" size="0.25 0.3 0.02" rgba="0.35 0.3 0.25 1" mass="50"/>
      <geom type="cylinder" pos="-0.18 -0.22 -0.1" size="0.025 0.1" rgba="0.35 0.3 0.25 1"/>
      <geom type="cylinder" pos="0.18 -0.22 -0.1" size="0.025 0.1" rgba="0.35 0.3 0.25 1"/>
      <geom type="cylinder" pos="-0.18 0.22 -0.1" size="0.025 0.1" rgba="0.35 0.3 0.25 1"/>
      <geom type="cylinder" pos="0.18 0.22 -0.1" size="0.025 0.1" rgba="0.35 0.3 0.25 1"/>
    </body>

    <!-- 机械臂：高基座使其能从上方够到桌面 -->
    <body name="pedestal" pos="0 0 0.2">
      <geom type="box" size="0.06 0.06 0.2" rgba="0.3 0.3 0.35 1" mass="20"/>
      <body name="base" pos="0 0 0.2">
        <geom type="cylinder" size="0.07 0.03" rgba="0.35 0.35 0.4 1" mass="5"/>

        <body name="arm1" pos="0 0 0.05">
          <joint name="joint1" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="8"/>
          <geom type="capsule" size="0.04" fromto="0 0 0 0 0 {L1}" rgba="0.3 0.55 0.85 1" mass="2"/>

          <body name="arm2" pos="0 0 {L1}">
            <joint name="joint2" type="hinge" axis="0 1 0" range="-3.0 3.0" damping="5"/>
            <geom type="capsule" size="0.035" fromto="0 0 0 0 0 {L2}" rgba="0.25 0.45 0.75 1" mass="1"/>

            <body name="gripper_base" pos="0 0 {L2}">
              <site name="ee_site" pos="0 0 0.02" size="0.005"/>
              <geom type="cylinder" size="0.03 0.012" rgba="0.35 0.35 0.4 1" mass="0.3"/>

              <body name="finger_left" pos="0 0.015 0.012">
                <joint name="finger_left" type="slide" axis="0 1 0" range="0 0.04" damping="2"/>
                <geom type="box" size="0.01 0.008 0.04" rgba="0.85 0.3 0.3 1" mass="0.05"
                      friction="2 1 0.01" condim="4"/>
              </body>
              <body name="finger_right" pos="0 -0.015 0.012">
                <joint name="finger_right" type="slide" axis="0 -1 0" range="0 0.04" damping="2"/>
                <geom type="box" size="0.01 0.008 0.04" rgba="0.85 0.3 0.3 1" mass="0.05"
                      friction="2 1 0.01" condim="4"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- 可抓取目标 (桌面上) -->
    <body name="target" pos="0.25 0 0.25">
      <freejoint name="target_free"/>
      <geom name="target_geom" type="box" size="0.02 0.02 0.02"
            rgba="1 0.4 0 1" mass="0.02" friction="2 1 0.01" condim="4"/>
    </body>
  </worldbody>

  <actuator>
    <position joint="joint1" kp="200" ctrlrange="-2.5 2.5"/>
    <position joint="joint2" kp="150" ctrlrange="-3.0 3.0"/>
    <position joint="finger_left" kp="80" ctrlrange="0 0.04"/>
    <position joint="finger_right" kp="80" ctrlrange="0 0.04"/>
  </actuator>
</mujoco>
"""


TABLE_X_MIN, TABLE_X_MAX = 0.08, 0.42
TABLE_Y_MIN, TABLE_Y_MAX = -0.015, 0.015
TABLE_Z = 0.245


@st.cache_resource
def init_env():
    model = mujoco.MjModel.from_xml_string(FRANKA_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def randomize_target(model, data):
    mujoco.mj_resetData(model, data)
    tx = np.random.uniform(TABLE_X_MIN, TABLE_X_MAX)
    ty = np.random.uniform(TABLE_Y_MIN, TABLE_Y_MAX)
    data.qpos[4] = tx
    data.qpos[5] = ty
    data.qpos[6] = TABLE_Z
    data.qpos[7] = 1.0
    data.qpos[8:11] = 0.0
    mujoco.mj_forward(model, data)


def inverse_kinematics(tx, tz):
    rx = tx
    rz = tz - BASE_Z
    d = np.sqrt(rx**2 + rz**2)
    d = np.clip(d, 0.01, L1 + L2 - 0.01)
    cos_q2 = np.clip((d**2 - L1**2 - L2**2) / (2 * L1 * L2), -1, 1)
    q2 = np.arccos(cos_q2)  # elbow-up: positive q2
    k1 = L1 + L2 * np.cos(q2)
    k2 = L2 * np.sin(q2)
    q1 = np.arctan2(rx, rz) - np.arctan2(k2, k1)
    return q1, q2


def get_ee_pos(model, data):
    site_id = model.site("ee_site").id
    return data.site_xpos[site_id].copy()


def get_target_pos(model, data):
    body_id = model.body("target").id
    return data.xpos[body_id].copy()


def run_grasp(model, data, total_steps, scene_ph, log_ph, chart_ph, prog, delay, az, el):
    dists, logs = [], []
    phase = "reach"
    grip_count = 0
    lift_step = 0
    substeps = 10

    for step in range(total_steps):
        mujoco.mj_forward(model, data)
        tp = get_target_pos(model, data)
        ee = get_ee_pos(model, data)
        dist = np.linalg.norm(ee - tp)
        dists.append(dist)

        if phase == "reach":
            q1, q2 = inverse_kinematics(tp[0], tp[2] + 0.10)
            data.ctrl[0], data.ctrl[1] = q1, q2
            data.ctrl[2], data.ctrl[3] = 0.04, 0.04
            if dist < 0.12:
                phase = "descend"
                logs.append(f"[{step+1:03d}] >> DESCEND (dist={dist:.3f})")

        elif phase == "descend":
            q1, q2 = inverse_kinematics(tp[0], tp[2])
            data.ctrl[0], data.ctrl[1] = q1, q2
            data.ctrl[2], data.ctrl[3] = 0.04, 0.04
            if dist < 0.05:
                phase = "grasp"
                logs.append(f"[{step+1:03d}] >> GRASP (dist={dist:.3f})")

        elif phase == "grasp":
            q1, q2 = inverse_kinematics(tp[0], tp[2])
            data.ctrl[0], data.ctrl[1] = q1, q2
            data.ctrl[2], data.ctrl[3] = 0.0, 0.0
            grip_count += 1
            if grip_count > 30:
                phase = "lift"
                lift_step = 0
                logs.append(f"[{step+1:03d}] >> LIFT")

        elif phase == "lift":
            lift_step += 1
            target_z = tp[2] + 0.003 * lift_step
            target_z = min(target_z, 0.65)
            q1, q2 = inverse_kinematics(tp[0], target_z)
            data.ctrl[0], data.ctrl[1] = q1, q2
            data.ctrl[2], data.ctrl[3] = 0.0, 0.0

        for _ in range(substeps):
            mujoco.mj_step(model, data)

        img = render_3d(model, data, step + 1, total_steps, phase, az, el)
        scene_ph.image(img, use_container_width=True)

        log_line = f"[{step+1:03d}] {phase:8s} dist={dist:.3f} ee=({ee[0]:+.3f},{ee[2]:+.3f}) obj=({tp[0]:+.3f},{tp[2]:+.3f})"
        logs.append(log_line)
        log_ph.code("\n".join(logs[-8:]), language="bash")
        chart_ph.line_chart(dists, use_container_width=True)
        prog.progress((step + 1) / total_steps)
        time.sleep(delay / 1000)

    mujoco.mj_forward(model, data)
    final_tp = get_target_pos(model, data)
    lifted = final_tp[2] > TABLE_Z + 0.03
    return dists, lifted


def _draw_box(ax, center, half, color, alpha=0.85):
    cx, cy, cz = center
    hx, hy, hz = half
    verts = np.array([
        [cx-hx, cy-hy, cz-hz], [cx+hx, cy-hy, cz-hz],
        [cx+hx, cy+hy, cz-hz], [cx-hx, cy+hy, cz-hz],
        [cx-hx, cy-hy, cz+hz], [cx+hx, cy-hy, cz+hz],
        [cx+hx, cy+hy, cz+hz], [cx-hx, cy+hy, cz+hz],
    ])
    faces = [
        [verts[0], verts[1], verts[5], verts[4]],
        [verts[2], verts[3], verts[7], verts[6]],
        [verts[0], verts[3], verts[7], verts[4]],
        [verts[1], verts[2], verts[6], verts[5]],
        [verts[0], verts[1], verts[2], verts[3]],
        [verts[4], verts[5], verts[6], verts[7]],
    ]
    ax.add_collection3d(Poly3DCollection(faces, alpha=alpha, facecolor=color, edgecolor=(0.2, 0.2, 0.2, 0.3), linewidth=0.4))


def _draw_capsule(ax, p0, p1, radius, color, alpha=0.9):
    d = np.array(p1) - np.array(p0)
    length = np.linalg.norm(d)
    if length < 1e-6:
        return
    d_norm = d / length
    if abs(d_norm[2]) < 0.99:
        perp1 = np.cross(d_norm, [0, 0, 1])
    else:
        perp1 = np.cross(d_norm, [1, 0, 0])
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(d_norm, perp1)
    t = np.linspace(0, 1, 12)
    theta = np.linspace(0, 2 * np.pi, 16)
    T, TH = np.meshgrid(t, theta)
    base = np.array(p0)
    X = base[0] + T * d[0] + radius * np.cos(TH) * perp1[0] + radius * np.sin(TH) * perp2[0]
    Y = base[1] + T * d[1] + radius * np.cos(TH) * perp1[1] + radius * np.sin(TH) * perp2[1]
    Z = base[2] + T * d[2] + radius * np.cos(TH) * perp1[2] + radius * np.sin(TH) * perp2[2]
    ax.plot_surface(X, Y, Z, color=color, alpha=alpha, shade=True)


def render_3d(model, data, step=0, total=50, phase="idle", azimuth=135, elevation=25):
    fig = plt.figure(figsize=(10, 7.5), facecolor="#0d1117")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0d1117")

    ax.set_xlim(-0.3, 0.6)
    ax.set_ylim(-0.45, 0.45)
    ax.set_zlim(-0.02, 0.88)
    ax.set_box_aspect([0.9, 0.9, 0.9])
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_axis_off()

    # 地面
    gx = np.linspace(-0.4, 0.7, 12)
    gy = np.linspace(-0.5, 0.5, 12)
    for x in gx:
        ax.plot([x, x], [gy[0], gy[-1]], [0, 0], color="#1a2030", linewidth=0.3, alpha=0.5)
    for y in gy:
        ax.plot([gx[0], gx[-1]], [y, y], [0, 0], color="#1a2030", linewidth=0.3, alpha=0.5)
    floor_v = [[(-0.4, -0.5, 0), (0.7, -0.5, 0), (0.7, 0.5, 0), (-0.4, 0.5, 0)]]
    ax.add_collection3d(Poly3DCollection(floor_v, alpha=0.3, facecolor="#121820"))

    # 桌子
    _draw_box(ax, (0.25, 0, 0.2), (0.25, 0.3, 0.02), "#6b5b4f", alpha=0.7)
    for lx, ly in [(-0.18, -0.22), (0.18, -0.22), (-0.18, 0.22), (0.18, 0.22)]:
        _draw_capsule(ax, (0.25+lx, ly, 0.0), (0.25+lx, ly, 0.18), 0.02, "#5a4d42", alpha=0.6)

    # 基座柱
    _draw_box(ax, (0, 0, 0.2), (0.06, 0.06, 0.2), "#3a3a42", alpha=0.7)

    # FK - 使用 MuJoCo body positions
    mujoco.mj_forward(model, data)
    base_pos = data.xpos[model.body("arm1").id].copy()
    elbow_pos = data.xpos[model.body("arm2").id].copy()
    ee_pos = data.xpos[model.body("gripper_base").id].copy()

    # 基座顶部圆盘
    ax.scatter(0, 0, 0.42, s=120, c="#4a4a55", edgecolors="#64ffda", linewidths=1, zorder=5, marker="o")

    # 臂段
    _draw_capsule(ax, base_pos, elbow_pos, 0.04, "#4a8ad4", alpha=0.9)
    _draw_capsule(ax, elbow_pos, ee_pos, 0.035, "#3a72b5", alpha=0.9)

    # 关节球
    ax.scatter(*base_pos, s=60, c="#7209b7", edgecolors="white", linewidths=0.8, zorder=5)
    ax.scatter(*elbow_pos, s=50, c="#9b59b6", edgecolors="white", linewidths=0.8, zorder=5)

    # 夹爪
    fl_pos = data.xpos[model.body("finger_left").id].copy()
    fr_pos = data.xpos[model.body("finger_right").id].copy()
    arm_dir = ee_pos - elbow_pos
    arm_len = np.linalg.norm(arm_dir)
    if arm_len > 1e-6:
        arm_dir = arm_dir / arm_len
    else:
        arm_dir = np.array([0, 0, 1])
    finger_len = 0.04
    fl_tip = fl_pos + arm_dir * finger_len
    fr_tip = fr_pos + arm_dir * finger_len

    ax.plot([fl_pos[0], fl_tip[0]], [fl_pos[1], fl_tip[1]], [fl_pos[2], fl_tip[2]],
            color="#e74c3c", linewidth=4, solid_capstyle="round")
    ax.plot([fr_pos[0], fr_tip[0]], [fr_pos[1], fr_tip[1]], [fr_pos[2], fr_tip[2]],
            color="#e74c3c", linewidth=4, solid_capstyle="round")
    ax.scatter(*ee_pos, s=40, c="#e74c3c", edgecolors="white", linewidths=0.6, zorder=5)

    # 目标
    tp = get_target_pos(model, data)
    _draw_box(ax, (tp[0], tp[1], tp[2]), (0.02, 0.02, 0.02), "#ff6600", alpha=0.9)
    ax.text(tp[0], tp[1], tp[2] + 0.05, "TARGET", fontsize=7, color="#ffcc44",
            ha="center", fontweight="bold", alpha=0.8)

    # 距离虚线
    dist = np.linalg.norm(ee_pos - tp)
    ax.plot([ee_pos[0], tp[0]], [ee_pos[1], tp[1]], [ee_pos[2], tp[2]],
            "--", color="#64ffda", alpha=0.3, linewidth=0.8)

    # HUD
    phase_colors = {"idle": "#888", "reach": "#4895ef", "descend": "#f77f00", "grasp": "#e74c3c", "lift": "#64ffda"}
    pc = phase_colors.get(phase, "#888")
    pct = int((step / max(total, 1)) * 100)
    for i, (txt, col) in enumerate([
        (f"Phase: {phase.upper()}", pc),
        (f"Step: {step}/{total} ({pct}%)", "#64ffda"),
        (f"Dist: {dist:.3f}m", "#64ffda"),
        (f"Time: {data.time:.2f}s", "#88aacc"),
    ]):
        ax.text2D(0.02, 0.95 - i * 0.05, txt, fontsize=9, color=col,
                  fontfamily="monospace", fontweight="bold", transform=ax.transAxes)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor="#0d1117", bbox_inches="tight", pad_inches=0.1)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


def metric_card(label, value, color=""):
    cc = f" {color}" if color else ""
    return f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value{cc}">{value}</div></div>'


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    model, data = init_env()

    if "stats" not in st.session_state:
        st.session_state.stats = {"attempts": 0, "success": 0}

    with st.sidebar:
        st.markdown("### 控制台")
        st.markdown("---")
        total_steps = st.slider("仿真步数", 30, 300, 150, step=10)
        step_delay = st.slider("步间延迟 (ms)", 10, 200, 50, step=10)
        st.markdown("---")
        st.markdown("#### 相机视角")
        cam_az = st.slider("方位角", 0, 360, 135)
        cam_el = st.slider("俯仰角", 5, 80, 25)
        st.markdown("---")
        if st.button("Randomize Target", use_container_width=True):
            randomize_target(model, data)
            st.rerun()
        if st.button("Reset All", use_container_width=True):
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            st.session_state.stats = {"attempts": 0, "success": 0}
            st.rerun()
        st.markdown("---")
        st.markdown("#### 抓取统计")
        stats = st.session_state.stats
        att = stats["attempts"]
        suc = stats["success"]
        rate = (suc / att * 100) if att > 0 else 0
        st.markdown(f"尝试: **{att}** &nbsp; 成功: **{suc}** &nbsp; 成功率: **{rate:.0f}%**")

    st.markdown("""
    <div class="hero-header">
        <h1>MuJoCo 3D Grasp Dashboard</h1>
        <p>MuJoCo Physics Engine &nbsp;|&nbsp; IK Control &nbsp;|&nbsp; 3D Visualization</p>
    </div>""", unsafe_allow_html=True)

    mujoco.mj_forward(model, data)
    ee = get_ee_pos(model, data)
    tp = get_target_pos(model, data)
    dist = np.linalg.norm(ee - tp)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(metric_card("Joint 1", f"{np.degrees(data.qpos[0]):.1f}°"), unsafe_allow_html=True)
    with m2:
        st.markdown(metric_card("Joint 2", f"{np.degrees(data.qpos[1]):.1f}°", "orange"), unsafe_allow_html=True)
    with m3:
        st.markdown(metric_card("Distance", f"{dist:.3f}m", "pink"), unsafe_allow_html=True)
    with m4:
        st.markdown(metric_card("Sim Time", f"{data.time:.2f}s", "blue"), unsafe_allow_html=True)

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    col_viz, col_info = st.columns([3, 1])

    with col_viz:
        st.markdown('<div class="panel"><div class="panel-title">3D Scene (MuJoCo Physics)</div></div>', unsafe_allow_html=True)
        scene_ph = st.empty()
        img = render_3d(model, data, 0, total_steps, "idle", cam_az, cam_el)
        scene_ph.image(img, use_container_width=True)

    with col_info:
        st.markdown('<div class="panel"><div class="panel-title">Mission Control</div></div>', unsafe_allow_html=True)
        run = st.button("Execute Grasp", type="primary", use_container_width=True)
        st.markdown('<div class="panel"><div class="panel-title">System Log</div></div>', unsafe_allow_html=True)
        log_ph = st.empty()
        log_ph.code("Awaiting command...", language="bash")
        st.markdown('<div class="panel"><div class="panel-title">Distance</div></div>', unsafe_allow_html=True)
        chart_ph = st.empty()

    if run:
        prog = st.progress(0)
        dists, lifted = run_grasp(model, data, total_steps, scene_ph, log_ph, chart_ph, prog, step_delay, cam_az, cam_el)
        prog.empty()

        st.session_state.stats["attempts"] += 1
        if lifted:
            st.session_state.stats["success"] += 1
            st.toast("Grasp SUCCESS! Object lifted.", icon="✅")
            st.success(f"抓取成功! 物体已被抬离桌面。")
        else:
            st.toast("Grasp FAILED. Object not lifted.", icon="❌")
            st.error(f"抓取失败。物体未被抬起。")


if __name__ == "__main__":
    main()
