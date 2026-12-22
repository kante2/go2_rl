"""Floating-base directional effective mass from the inertial tree of the Go2 URDF."""

import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

LEGS = ["FR", "FL", "RR", "RL"]


def vec(element, key):
    return np.fromstring(element.get(key, "0 0 0"), sep=" ")


def transform(parent, element):
    p, r = parent
    o = element.find("origin")
    return p + r @ vec(o, "xyz"), r @ Rotation.from_euler("xyz", vec(o, "rpy")).as_matrix()


def mass(model, q, quat, leg):
    # Base twist expressed about the base origin in the base frame.
    n = len(q)
    tree = ET.parse(model.path).getroot()
    links = {l.get("name"): l for l in tree.findall("link")}
    order = [s + "_" + j + "_joint" for s in LEGS for j in ("hip", "thigh", "calf")]
    axes = np.zeros((n, 18, 3))
    axes[:, 3:6] = np.eye(3)
    center = np.zeros_like(axes)
    pose = {"base": (np.zeros((n, 3)), np.broadcast_to(np.eye(3), (n, 3, 3)))}
    path = {"base": [3, 4, 5]}
    for j in tree.findall("joint"):
        a, b = j.find("parent").get("link"), j.find("child").get("link")
        p, r = transform(pose[a], j)
        path[b] = list(path[a])
        if j.get("type") == "revolute":
            i = order.index(j.get("name"))
            axis = vec(j.find("axis"), "xyz")
            axes[:, 6 + i] = r @ axis
            center[:, 6 + i] = p
            r = r @ Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
            path[b].append(6 + i)
        pose[b] = (p, r)

    def jac(k, p):
        rot = np.zeros_like(axes)
        rot[:, path[k]] = axes[:, path[k]]
        trans = np.cross(rot, p[:, None, :] - center)
        trans[:, :3] = np.eye(3)
        return trans, rot

    M = np.zeros((n, 18, 18))
    J = np.zeros((n, 18))
    normal = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()[:, 2, :]
    for k, (p, r) in pose.items():
        if k.endswith("_foot"):
            i = LEGS.index(k[:2])
            jt = jac(k, p)[0]
            ref = model.position_jacobian(k[:2].lower(), q[:, 3 * i : 3 * i + 3])
            np.testing.assert_allclose(p, ref[0], atol=1e-8)
            np.testing.assert_allclose(
                jt[:, 6 + 3 * i : 9 + 3 * i], ref[1].transpose(0, 2, 1), atol=1e-8
            )
            J[leg == i] = np.einsum("nij,nj->ni", jt, normal)[leg == i]
        inert = links[k].find("inertial")
        if inert is None or not float(inert.find("mass").get("value")):
            continue
        pos, rot = transform((p, r), inert)
        attrs = inert.find("inertia").attrib
        inertia = np.array([[float(attrs["i" + "".join(sorted(a + b))]) for a in "xyz"] for b in "xyz"])
        v, w = jac(k, pos)
        w = w @ rot
        M += float(inert.find("mass").get("value")) * (
            v @ v.transpose(0, 2, 1)
        ) + w @ inertia @ w.transpose(0, 2, 1)
    np.linalg.cholesky(M)
    return 1 / (J * np.linalg.solve(M, J[..., None])[..., 0]).sum(1)
