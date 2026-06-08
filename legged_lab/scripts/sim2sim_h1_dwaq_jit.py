"""Checkpoint-free interactive H1 DWAQ sim2sim, driven by the EXPORTED TorchScript
policy (LeggedLabDeploy/policy/h1_dwaq_phase/policy.pt).

Use this when you don't have a training checkpoint locally but want to drive the
deployed policy in MuJoCo and watch the startup transient.

  # interactive viewer (needs a display) — keyboard: 8/2 fwd/back, 4/6 left/right,
  # 7/9 turn, 5 stop:
  python legged_lab/scripts/sim2sim_h1_dwaq_jit.py

  # raw vs soft-start comparison, headless (no display), prints the startup jump:
  python legged_lab/scripts/sim2sim_h1_dwaq_jit.py --headless --soft_start 0
  python legged_lab/scripts/sim2sim_h1_dwaq_jit.py --headless --soft_start 25

By default soft_start=0 (RAW) so the startup jump is visible; pass --soft_start 25
to apply the 0.5 s ramp fix and compare.
"""
import argparse
import os
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
DEF_POLICY = f"{REPO}/LeggedLabDeploy/policy/h1_dwaq_phase/policy.pt"
DEF_SCENE = f"{REPO}/TienKung-Lab/legged_lab/assets/h1_description/mjcf/scene.xml"

MUJOCO_DOF_NAMES = [
    "left_hip_yaw_joint", "left_hip_roll_joint", "left_hip_pitch_joint", "left_knee_joint", "left_ankle_joint",
    "right_hip_yaw_joint", "right_hip_roll_joint", "right_hip_pitch_joint", "right_knee_joint", "right_ankle_joint",
    "torso_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
]
LAB_DOF_NAMES = [
    "left_hip_yaw_joint", "right_hip_yaw_joint", "torso_joint", "left_hip_roll_joint", "right_hip_roll_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint", "left_knee_joint", "right_knee_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint", "left_ankle_joint", "right_ankle_joint",
    "left_elbow_joint", "right_elbow_joint",
]
CONTROLLED = [
    "left_hip_yaw_joint", "right_hip_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint",
    "left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint",
    "left_ankle_joint", "right_ankle_joint",
]
DEFAULT_DOF_MJ = np.array(
    [0.0, 0.0, -0.28, 0.79, -0.52, 0.0, 0.0, -0.28, 0.79, -0.52,
     0.0, 0.20, 0.0, 0.0, 0.32, 0.20, 0.0, 0.0, 0.32], dtype=np.float32)
KPS_MJ = np.array([200, 200, 200, 300, 40, 200, 200, 200, 300, 40,
                   300, 100, 50, 50, 50, 100, 50, 50, 50], dtype=np.float32)
KDS_MJ = np.array([5, 5, 5, 6, 2, 5, 5, 5, 6, 2,
                   6, 2, 2, 2, 2, 2, 2, 2, 2], dtype=np.float32)
HIST, NOBS, NACT = 5, 43, 10
PERIOD, OFFSET, DT, DECIM, ASCALE = 0.8, 0.5, 0.005, 4, 0.25


def gravity_orientation(q):
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z)], dtype=np.float32)


class H1DwaqJitSim:
    def __init__(self, policy_path, scene_path, soft_start_steps=0, init_cmd=(0, 0, 0)):
        import mujoco
        self.mujoco = mujoco
        self.policy = torch.jit.load(policy_path).eval()
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.model.opt.timestep = DT
        self.data = mujoco.MjData(self.model)
        self.soft_start_steps = soft_start_steps

        mj = {n: i for i, n in enumerate(MUJOCO_DOF_NAMES)}
        lab = {n: i for i, n in enumerate(LAB_DOF_NAMES)}
        self.mj2lab = [mj[n] for n in LAB_DOF_NAMES]
        self.lab2mj = [lab[n] for n in MUJOCO_DOF_NAMES]
        self.def_lab = DEFAULT_DOF_MJ[self.mj2lab]
        self.ctrl_lab = [lab[n] for n in CONTROLLED]

        # 部署侧安全网 (解耦兜底): 把 PD 目标钳到 MJCF 关节硬限位。无论策略输出多离谱
        # (例如冷启动 hip_yaw ~33 -> 目标 8.36 rad), 下发到 PD 的目标都不出限位。
        jr = self.model.jnt_range  # (njnt, 2)
        jid = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in MUJOCO_DOF_NAMES]
        missing = [n for n, i in zip(MUJOCO_DOF_NAMES, jid) if i < 0]
        assert not missing, f"joint(s) not found in MuJoCo model, cannot build clamp limits: {missing}"
        self.qpos_lo = np.array([jr[i, 0] for i in jid], dtype=np.float32)
        self.qpos_hi = np.array([jr[i, 1] for i in jid], dtype=np.float32)

        self.data.qpos[:3] = [0, 0, 1.05]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qpos[7:26] = DEFAULT_DOF_MJ
        mujoco.mj_forward(self.model, self.data)

        self.command_vel = np.array(init_cmd, dtype=np.float32)
        self.action = np.zeros(NACT, dtype=np.float32)
        self.gait_t = 0.0
        self.step_i = 0
        self.hist = np.tile(self._obs(), (HIST, 1))  # fill history with first frame (matches deploy)

    def _obs(self):
        d = self.data
        jp = (d.qpos[7:26] - DEFAULT_DOF_MJ)[self.mj2lab][self.ctrl_lab]
        jv = d.qvel[6:25][self.mj2lab][self.ctrl_lab]
        pl, pr = (self.gait_t % PERIOD) / PERIOD, ((self.gait_t / PERIOD) + OFFSET) % 1.0
        gp = np.array([np.sin(2 * np.pi * pl), np.sin(2 * np.pi * pr),
                       np.cos(2 * np.pi * pl), np.cos(2 * np.pi * pr)], dtype=np.float32)
        obs = np.concatenate([d.qvel[3:6].astype(np.float32), gravity_orientation(d.qpos[3:7]),
                              self.command_vel, jp, jv, np.clip(self.action, -100, 100), gp]).astype(np.float32)
        return np.clip(obs, -100, 100)

    def policy_step(self):
        """One control step; returns (applied_target_delta_max, ramp)."""
        self.hist = np.concatenate([self.hist[1:], self._obs()[None]], axis=0)
        with torch.inference_mode():
            self.action = self.policy(torch.from_numpy(self.hist.reshape(1, -1)).clip(-100, 100)) \
                .clip(-100, 100).numpy().squeeze().astype(np.float32)
        ramp = 1.0 if self.soft_start_steps == 0 else min(1.0, self.step_i / self.soft_start_steps)
        tgt = self.def_lab.copy()
        tgt[self.ctrl_lab] = tgt[self.ctrl_lab] + self.action * ASCALE * ramp
        self.tgt_mj = tgt[self.lab2mj]
        # 安全网: PD 目标钳到关节硬限位 (无论 ramp / 策略输出如何, 都不会顶穿限位)
        self.tgt_mj = np.clip(self.tgt_mj, self.qpos_lo, self.qpos_hi)
        self.step_i += 1
        return float(np.abs(self.action * ASCALE * ramp).max()), ramp

    def physics(self):
        for _ in range(DECIM):
            tau = KPS_MJ * (self.tgt_mj - self.data.qpos[7:26]) - KDS_MJ * self.data.qvel[6:25]
            self.data.ctrl[:] = tau
            self.mujoco.mj_step(self.model, self.data)
        self.gait_t += DECIM * DT

    def adjust_cmd(self, idx, inc):
        self.command_vel[idx] += inc
        if idx == 0:
            self.command_vel[0] = float(np.clip(self.command_vel[0], 0.0, 1.0))
        elif idx == 2:
            self.command_vel[2] = float(np.clip(self.command_vel[2], -1.57, 1.57))
        self.command_vel[1] = 0.0

    # --- modes -----------------------------------------------------------
    def run_headless(self, seconds):
        n = int(seconds / (DT * DECIM))
        first_jump = None
        peak_qvel = 0.0
        for _ in range(n):
            jump, _ = self.policy_step()
            if first_jump is None:
                first_jump = jump
                print(f"\n>>> STARTUP (soft_start={self.soft_start_steps}): "
                      f"first action max={np.abs(self.action).max():.2f}  ->  "
                      f"target jump={first_jump:.3f} rad ({np.degrees(first_jump):.1f} deg)")
            self.physics()
            peak_qvel = max(peak_qvel, float(np.abs(self.data.qvel[6:25]).max()))
        print(f"<<< after {seconds:.1f}s: height={self.data.qpos[2]:.3f}m  "
              f"upright cos_tilt={-gravity_orientation(self.data.qpos[3:7])[2]:.3f}  "
              f"peak joint vel={peak_qvel:.1f} rad/s\n")

    def run_viewer(self, seconds):
        import mujoco.viewer
        try:
            from pynput import keyboard
        except ModuleNotFoundError:
            keyboard = None

        listener = None
        if keyboard is None:
            print("[WARN] pynput not installed; keyboard velocity controls disabled")
        else:
            NUMPAD_VK = {65436: "8", 65438: "2", 65433: "4", 65435: "6", 65429: "7", 65431: "9", 65437: "5",
                         104: "8", 98: "2", 100: "4", 102: "6", 103: "7", 105: "9", 101: "5"}

            def handle(c):
                if c == "8": self.adjust_cmd(0, 0.2)
                elif c == "2": self.adjust_cmd(0, -0.2)
                elif c == "4": self.adjust_cmd(1, 0.2)
                elif c == "6": self.adjust_cmd(1, -0.2)
                elif c == "7": self.adjust_cmd(2, 0.3)
                elif c == "9": self.adjust_cmd(2, -0.3)
                elif c == "5": self.command_vel[:] = 0.0; print("[INFO] command zeroed")

            def on_press(key):
                try:
                    if key.char and key.char in "12346789":
                        handle(key.char); return
                except AttributeError:
                    pass
                try:
                    if key.vk in NUMPAD_VK:
                        handle(NUMPAD_VK[key.vk])
                except AttributeError:
                    pass

            listener = keyboard.Listener(on_press=on_press); listener.start()
        print("\n[INFO] keys: 8/2 fwd/back  4/6 left/right  7/9 turn  5 stop   (Ctrl+C to quit)")
        print(f"[INFO] soft_start_steps={self.soft_start_steps} "
              f"({'RAW — startup jump visible' if self.soft_start_steps == 0 else 'ramp fix on'})")
        viewer = mujoco.viewer.launch_passive(self.model, self.data)
        try:
            while viewer.is_running() and self.data.time < seconds:
                jump, _ = self.policy_step()
                if self.step_i == 1:
                    print(f"\n>>> FIRST STEP target jump = {jump:.3f} rad ({np.degrees(jump):.1f} deg), "
                          f"action max={np.abs(self.action).max():.2f}\n")
                for _ in range(DECIM):
                    t0 = time.time()
                    tau = KPS_MJ * (self.tgt_mj - self.data.qpos[7:26]) - KDS_MJ * self.data.qvel[6:25]
                    self.data.ctrl[:] = tau
                    self.mujoco.mj_step(self.model, self.data)
                    viewer.sync()
                    dt = DT - (time.time() - t0)
                    if dt > 0:
                        time.sleep(dt)
                self.gait_t += DECIM * DT
                if self.step_i % 100 == 0:
                    print(f"[INFO] t={self.data.time:.1f}s cmd={self.command_vel} h={self.data.qpos[2]:.3f}")
        except KeyboardInterrupt:
            print("\n[INFO] interrupted")
        finally:
            if listener is not None:
                listener.stop()
            viewer.close()


def main():
    p = argparse.ArgumentParser(description="Checkpoint-free H1 DWAQ sim2sim (exported policy)")
    p.add_argument("--policy", default=DEF_POLICY)
    p.add_argument("--scene", default=DEF_SCENE)
    p.add_argument("--duration", type=float, default=100.0)
    p.add_argument("--soft_start", type=int, default=0, help="ramp steps (0=raw, 25=0.5s fix)")
    p.add_argument("--headless", action="store_true", help="no viewer; print startup transient")
    p.add_argument("--vx", type=float, default=0.0)
    args = p.parse_args()

    for path, what in [(args.policy, "policy"), (args.scene, "scene")]:
        if not os.path.isfile(path):
            print(f"[ERROR] {what} not found: {path}")
            return

    sim = H1DwaqJitSim(args.policy, args.scene, soft_start_steps=args.soft_start, init_cmd=(args.vx, 0, 0))
    print("=" * 60)
    print(f"H1 DWAQ sim2sim (exported policy)  policy={os.path.basename(args.policy)}")
    print(f"scene={os.path.basename(args.scene)}  soft_start={args.soft_start}  vx={args.vx}")
    print("=" * 60)
    if args.headless:
        sim.run_headless(min(args.duration, 5.0))
    else:
        sim.run_viewer(args.duration)


if __name__ == "__main__":
    main()
