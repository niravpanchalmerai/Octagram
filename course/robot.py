"""Maven as numbers: the one place that says what a 16-D state or action means.

Every later part (demos, normalisation, model, simulator) imports this file, so a joint can never
silently change order between training and running.

    index  0-6    left arm   (radians)
    index  7-13   right arm  (radians)
    index  14     left gripper   0 = closed, 1 = open
    index  15     right gripper  0 = closed, 1 = open

Kinematics only: meshes are stripped, so there is no contact, gravity or motor here. Physics comes
with the simulator lesson. Run `uv run python robot.py` to print the contract.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

URDF = Path(__file__).resolve().parents[1] / "maven" / "maven_dex1.urdf"
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
SIDES = ("left", "right")
ARM_JOINTS = [f"{s}_{j}_joint" for s in SIDES for j in ARM]
NAMES = ARM_JOINTS + ["left_gripper", "right_gripper"]
DIM = len(NAMES)                              # 16
ARM_SLICE = {"left": slice(0, 7), "right": slice(7, 14)}
GRIP = {"left": 14, "right": 15}
FINGER_CLOSED, FINGER_OPEN = -0.02, 0.0245    # metres of finger travel, from the URDF limits

# Forearms forward, hands apart, grippers open.
HOME = np.zeros(DIM)
HOME[[14, 15]] = 1.0


class Maven:
    def __init__(self, urdf=URDF):
        root = ET.parse(urdf).getroot()
        for link in root.findall("link"):
            for tag in ("visual", "collision"):
                for e in link.findall(tag):
                    link.remove(e)
        comp = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
        comp.set("fusestatic", "false")       # keep fixed frames such as the grasp frame
        self.m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in ARM_JOINTS])
        self.dadr = np.array([self.m.joint(n).dofadr[0] for n in ARM_JOINTS])
        self.low = np.array([self.m.joint(n).range[0] for n in ARM_JOINTS])
        self.high = np.array([self.m.joint(n).range[1] for n in ARM_JOINTS])
        self.fingers = {s: [self.m.joint(f"{s}_dex1_finger_joint_{k}").qposadr[0] for k in (1, 2)] for s in SIDES}
        self.grasp = {s: self.m.body(f"{s}_dex1_grasp_frame").id for s in SIDES}

    def set(self, a):
        """Put the robot in the pose described by one 16-D vector."""
        self.d.qpos[self.qadr] = a[:14]
        for s in SIDES:                       # one gripper number drives both fingers
            self.d.qpos[self.fingers[s]] = FINGER_CLOSED + a[GRIP[s]] * (FINGER_OPEN - FINGER_CLOSED)
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def hands(self, a):
        """Forward kinematics: 16-D vector -> {side: grasp-frame xyz in the pelvis frame, metres}."""
        self.set(a)
        return {s: self.d.xpos[self.grasp[s]].copy() for s in SIDES}

    def reach(self, side, target, start=HOME, iters=100, tol=2e-3):
        """Inverse kinematics by damped least squares, position only: which arm pose puts this hand
        at `target`? Returns the 16-D pose, or None if it does not get within `tol` metres."""
        a, sl = start.copy(), ARM_SLICE[side]
        jac = np.zeros((3, self.m.nv))
        for _ in range(iters):
            self.set(a)
            err = target - self.d.xpos[self.grasp[side]]
            if np.linalg.norm(err) < tol:
                return a
            mujoco.mj_jacBody(self.m, self.d, jac, None, self.grasp[side])
            J = jac[:, self.dadr[sl]]
            step = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), err)
            a[sl] = np.clip(a[sl] + np.clip(step, -0.2, 0.2), self.low[sl], self.high[sl])
        return None


if __name__ == "__main__":
    r = Maven()
    print(f"{DIM}-D state / action")
    for i, n in enumerate(NAMES):
        lim = (r.low[i], r.high[i]) if i < 14 else (0, 1)
        print(f"  {i:2d}  {n:28s} {lim[0]:6.2f} .. {lim[1]:5.2f}  {'rad' if i < 14 else '(0 closed, 1 open)'}")
    for s, p in r.hands(HOME).items():
        print(f"home, {s} hand at x={p[0]:.3f} y={p[1]:+.3f} z={p[2]:.3f} m from the pelvis")
