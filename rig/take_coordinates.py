"""Recording-relative 3D coordinates. Active Hamilton quaternions use (w, x, y, z)."""
import json
from pathlib import Path

import numpy as np


QUAT_FIELDS = tuple(f'object_to_cam1_q{axis}' for axis in 'wxyz')
OBSERVATION_FIELDS = ('supplied_camera_mask', 'verified_camera_mask', 'keypoint_camera_mask', 'measurement_gap')
RPY_FIELDS = ('roll_deg', 'pitch_deg', 'yaw_deg')
CHART_FIELDS = ('frd_delta_x_mm', 'frd_delta_y_mm', 'frd_delta_z_mm',
                'frd_extrinsic_roll_deg', 'frd_extrinsic_pitch_deg', 'frd_extrinsic_yaw_deg',
                'frd_intrinsic_yaw_deg', 'frd_intrinsic_pitch_deg', 'frd_intrinsic_roll_deg')
CONJUGATE = np.array([1., -1., -1., -1.])


def camera_mask(slots):
    return sum(1 << (s - 1) for s in slots)


def frd_vector(optical):
    """Right/down/forward optical components → forward/right/down components."""
    return np.asarray(optical)[..., [2, 0, 1]]


def frd_attitude(optical_q):
    """Change both bases of an active orientation: R_frd = C R_opt Cᵀ.

    Conjugating a Hamilton quaternion by this proper rotation preserves w
    and rotates its vector part, including for an arbitrary tilted body.
    """
    return np.asarray(optical_q)[..., [0, 3, 1, 2]]


def camera_quaternion(rotation):
    """Choose the largest diagonal of 4 q qᵀ, including at half turns."""
    (a,b,c),(d,e,f),(g,h,i) = rotation
    products = np.array([[1+a+e+i, h-f, c-g, d-b],
                         [h-f, 1+a-e-i, d+b, g+c],
                         [c-g, d+b, 1-a+e-i, h+f],
                         [d-b, g+c, h+f, 1-a-e+i]])
    q = products[np.argmax(products.diagonal())]
    return q / np.linalg.norm(q)


def multiply(a, b):
    """Hamilton product, broadcasting over samples. b acts first."""
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate((aw*bw - np.sum(av*bv, axis=-1, keepdims=True),
                           aw*bv + bw*av + np.cross(av,bv)), axis=-1)


def from_rpy(angles):
    roll, pitch, yaw = np.deg2rad(angles.T) / 2
    cr, cp, cy = np.cos([roll,pitch,yaw])
    sr, sp, sy = np.sin([roll,pitch,yaw])
    return np.column_stack((cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                            cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy))


def fixed_xyz(q):
    """Decompose Rz(yaw) Ry(pitch) Rx(roll). At a pole choose yaw = 0."""
    w,x,y,z = q.T
    r00, r10 = 1-2*(y*y+z*z), 2*(x*y+w*z)
    horizontal = np.hypot(r00,r10)
    pitch = np.arctan2(2*(w*y-x*z), horizontal)
    roll = np.where(horizontal < 1e-10, np.arctan2(2*(w*x-y*z), 1-2*(x*x+z*z)),
                    np.arctan2(2*(y*z+w*x), 1-2*(x*x+y*y)))
    yaw = np.where(horizontal < 1e-10, 0., np.arctan2(r10,r00))
    return np.rad2deg(np.stack((roll,pitch,yaw), axis=-1))


def relative_angles(start, current, *, fixed=True, body=True):
    inverse = start * CONJUGATE
    # R(t) = R_fixed R(0) = R(0) R_body. Moving ZYX returns yaw, pitch, roll.
    extrinsic = fixed_xyz(multiply(current, inverse)) if fixed else None
    intrinsic = fixed_xyz(multiply(inverse, current))[...,::-1] if body else None
    return extrinsic, intrinsic


def columns(table, names):
    missing = np.full(len(table), np.nan)
    return np.column_stack([table[name] if name in table.dtype.names else missing for name in names]).astype(float, copy=False)


def read_table(folder):
    table = np.genfromtxt(folder/'motion_pose.csv', delimiter=',', names=True, ndmin=1, encoding='utf-8-sig')
    return table[np.isfinite(table['time_s'])]


def chart_inputs(folder):
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root/'rig/rotation_angles.py', root/'rig/rotation_history.py',
             root/'rig/turn_counter.py', root/'tools/motion_results.py', root/'tools/export_font.py']
    font = root/'tools/assets/Pretendard-Regular.ttf'
    if font.is_file():
        paths.append(font)
    calibration = folder/'calibration.json'
    if calibration.is_file():
        paths.append(calibration)
    return paths


def pose_reference(folder):
    try:
        with (folder/'calibration.json').open(encoding='utf-8-sig') as src:
            reference = json.load(src).get('pose_reference') or {}
        rotation = np.asarray(reference.get('rotation'), dtype=float)
        if (rotation.shape == (3,3) and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                and np.linalg.det(rotation) > 0):
            return rotation
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


def take_coordinates(table, reference_rotation=None):
    """Return FRD displacement (mm), fixed CAM 01 XYZ and moving body ZYX (degrees).

    Each origin is its first measured sample in this take. A legacy relative
    attitude without an absolute reference only identifies one of the frames.
    """
    position = columns(table, [f'delta_{axis}_mm' for axis in 'xyz'])
    centers = columns(table, [f'center_{axis}_mm' for axis in 'xyz'])
    has_center = np.isfinite(centers).all(axis=1)
    if has_center.any():
        # Place legacy displacement-only samples in the same CAM 01 frame.
        common = np.flatnonzero(has_center & np.isfinite(position).all(axis=1))
        if common.size:
            anchor = common[0]
            position += centers[anchor] - position[anchor]
        else:
            position.fill(np.nan)
        position[has_center] = centers[has_center]
    position[~np.isfinite(position).all(axis=1)] = np.nan
    measured = np.flatnonzero(np.isfinite(position).all(axis=1))
    if measured.size:
        position -= position[measured[0]]
    position = frd_vector(position)
    missing = np.full((len(table),3), np.nan)
    q, absolute, camera_axes = optical_quaternions(table, reference_rotation)
    valid = np.isfinite(q).all(axis=1)
    if not valid.any():
        return position, missing, missing.copy()
    q = frd_attitude(q)
    fixed, body = relative_angles(q[np.flatnonzero(valid)[0]], q,
                                  fixed=absolute or camera_axes, body=absolute or not camera_axes)
    return position, missing if fixed is None else fixed, missing if body is None else body


def optical_quaternions(table, reference_rotation=None):
    """Normalized absolute optical attitude, or the recoverable legacy relative attitude."""
    absolute = all(k in table.dtype.names for k in QUAT_FIELDS)
    camera_axes = 'rotation_frame_slot' in table.dtype.names
    if absolute:
        q = columns(table, QUAT_FIELDS)
        absolute = np.any(np.isfinite(q).all(axis=1) & (np.linalg.norm(q,axis=1) > 1e-12))
    if not absolute:
        q = from_rpy(columns(table, RPY_FIELDS))
        if reference_rotation is not None:
            ref = camera_quaternion(reference_rotation)
            q = multiply(q, ref) if camera_axes else multiply(ref, q)
            absolute = True
    norm = np.linalg.norm(q, axis=1)
    valid = np.isfinite(norm) & (norm > 1e-12)
    q = np.divide(q, norm[:,None], out=np.full_like(q,np.nan), where=valid[:,None])
    return q, absolute, camera_axes


def relative_quaternion(start, current, previous=None):
    q = multiply(current, start*CONJUGATE)
    q /= np.linalg.norm(q)
    if previous is not None and q@previous < 0:
        q = -q
    return q


def recorded_quaternions(table, reference_rotation=None):
    optical, absolute, camera_axes = optical_quaternions(table, reference_rotation)
    relative = np.full_like(optical, np.nan)
    valid = np.flatnonzero(np.isfinite(optical).all(axis=1))
    if valid.size and (absolute or camera_axes):
        q = frd_attitude(optical)
        previous = None
        for i in valid:
            previous = relative[i] = relative_quaternion(q[valid[0]],q[i],previous)
    return relative, optical if absolute else np.full_like(optical,np.nan)
