"""CLI for offline non-causal spatiotemporal motion capture reconstruction."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from rig.common import load_json
from rig.offline_mocap import reconstruct_take
from rig.take_coordinates import camera_quaternion, frd_attitude, frd_vector, relative_angles, relative_quaternion


def export_offline_csv(take_folder: Path, output_csv: Path, *, interpolate_gaps: bool = True):
    timeline, summary = reconstruct_take(take_folder, interpolate_gaps=interpolate_gaps)
    cal = load_json(take_folder / "calibration.json")
    ref = cal.get("pose_reference")
    plot_center = None
    plot_attitude = None
    prev_quat = None
    if ref and ref.get("rotation"):
        plot_attitude = frd_attitude(camera_quaternion(np.asarray(ref["rotation"], dtype=float)))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "time_s", "provenance", "used_camera_mask",
        "center_x_mm", "center_y_mm", "center_z_mm",
        "frd_delta_x_mm", "frd_delta_y_mm", "frd_delta_z_mm",
        "object_to_cam1_qw", "object_to_cam1_qx", "object_to_cam1_qy", "object_to_cam1_qz",
        "rel_qw", "rel_qx", "rel_qy", "rel_qz",
        "frd_extrinsic_roll_deg", "frd_extrinsic_pitch_deg", "frd_extrinsic_yaw_deg",
    ]
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in timeline:
            mask = sum(1 << (slot - 1) for slot in s.used_slots)
            if s.pose is None:
                writer.writerow(dict(
                    time_s=f"{s.time_s:.6f}", provenance=s.provenance, used_camera_mask=0,
                    **{k: "nan" for k in fields[3:]}
                ))
                continue
            c_mm = s.pose.translation * 1000.0
            if plot_center is None:
                plot_center = c_mm.copy()
            frd_d = frd_vector(c_mm - plot_center)
            opt_q = camera_quaternion(s.pose.rotation)
            att = frd_attitude(opt_q)
            if plot_attitude is None:
                plot_attitude = att.copy()
            prev_quat = relative_quaternion(plot_attitude, att, prev_quat)
            ext_deg, _ = relative_angles(plot_attitude, att)
            writer.writerow(dict(
                time_s=f"{s.time_s:.6f}",
                provenance=s.provenance,
                used_camera_mask=mask,
                center_x_mm=f"{c_mm[0]:.6f}",
                center_y_mm=f"{c_mm[1]:.6f}",
                center_z_mm=f"{c_mm[2]:.6f}",
                frd_delta_x_mm=f"{frd_d[0]:.6f}",
                frd_delta_y_mm=f"{frd_d[1]:.6f}",
                frd_delta_z_mm=f"{frd_d[2]:.6f}",
                object_to_cam1_qw=f"{opt_q[0]:.9f}",
                object_to_cam1_qx=f"{opt_q[1]:.9f}",
                object_to_cam1_qy=f"{opt_q[2]:.9f}",
                object_to_cam1_qz=f"{opt_q[3]:.9f}",
                rel_qw=f"{prev_quat[0]:.9f}",
                rel_qx=f"{prev_quat[1]:.9f}",
                rel_qy=f"{prev_quat[2]:.9f}",
                rel_qz=f"{prev_quat[3]:.9f}",
                frd_extrinsic_roll_deg=f"{ext_deg[0]:.6f}",
                frd_extrinsic_pitch_deg=f"{ext_deg[1]:.6f}",
                frd_extrinsic_yaw_deg=f"{ext_deg[2]:.6f}",
            ))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", type=Path, help="Recording directory path")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--no-interpolate", action="store_true", help="Leave gaps empty instead of tagging interpolated_gap")
    args = parser.parse_args()
    report = export_offline_csv(args.take, args.output, interpolate_gaps=not args.no_interpolate)
    print(json.dumps(report, ensure_ascii=False, indent=2))
