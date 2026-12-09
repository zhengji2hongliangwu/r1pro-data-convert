#!/usr/bin/env python3
"""分析星海图 data_collection 产出的 mcap（只读）。

输出：
    - 每个话题的实际频率、平均消息大小、时间戳间隔（p50/p99/max）
    - 关节运动范围/行程、夹爪指令与反馈
    - 相机：帧率、格式、字节大小、亮度/清晰度/重复帧（JPEG 采样解码；h264 不解码）
    - 时间对齐：腕部/头部左右、图像 vs 关节的最近邻偏差
    - 目标 vs 反馈的跟踪误差
    - 自动质量标记（无深度、夹爪未动、低运动量、丢帧、时间偏差大等）

用法：
    python analyze_mcap.py --bag <bag目录或.mcap> --out logs/analysis_xxx.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

SELECTED = [
    "/hdas/feedback_arm_left",
    "/hdas/feedback_arm_right",
    "/hdas/feedback_gripper_left",
    "/hdas/feedback_gripper_right",
    "/hdas/feedback_torso",
    "/motion_target/target_joint_state_arm_left",
    "/motion_target/target_joint_state_arm_right",
    "/motion_target/target_position_gripper_left",
    "/motion_target/target_position_gripper_right",
    "/hdas/camera_wrist_left/color/image_raw/compressed",
    "/hdas/camera_wrist_right/color/image_raw/compressed",
    "/hdas/camera_head/left_raw/image_raw_color/compressed",
    "/hdas/camera_head/right_raw/image_raw_color/compressed",
    "/vr_pose",
    "/hdas/feedback_status_arm_left",
    "/hdas/feedback_status_arm_right",
]

CAMERAS = [t for t in SELECTED if "camera" in t]
DEPTH_TOPICS = [
    "/hdas/camera_wrist_left/aligned_depth_to_color/image_raw",
    "/hdas/camera_wrist_right/aligned_depth_to_color/image_raw",
]


def find_mcap(path: Path) -> Path:
    if path.is_file():
        return path
    files = sorted(path.rglob("*.mcap"))
    if not files:
        raise FileNotFoundError(f"{path} 下没有 .mcap")
    return files[0]


def stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def gap_stats(times_ns: list[int]) -> dict:
    if len(times_ns) < 2:
        return {"p50_ms": None, "p99_ms": None, "max_ms": None}
    dt = np.diff(np.asarray(times_ns, dtype=np.int64)) / 1e6
    return {
        "p50_ms": round(float(np.percentile(dt, 50)), 2),
        "p99_ms": round(float(np.percentile(dt, 99)), 2),
        "max_ms": round(float(dt.max()), 2),
    }


def nearest_skew_ms(a_ns: np.ndarray, b_ns: np.ndarray) -> dict:
    if len(a_ns) == 0 or len(b_ns) == 0:
        return {"p50_ms": None, "p95_ms": None, "max_ms": None}
    b = np.sort(b_ns)
    idx = np.searchsorted(b, a_ns)
    idx = np.clip(idx, 1, len(b) - 1)
    left, right = b[idx - 1], b[idx]
    nearest = np.where(np.abs(a_ns - left) <= np.abs(a_ns - right), left, right)
    skew = np.abs(a_ns - nearest) / 1e6
    return {
        "p50_ms": round(float(np.percentile(skew, 50)), 2),
        "p95_ms": round(float(np.percentile(skew, 95)), 2),
        "max_ms": round(float(skew.max()), 2),
    }


def quality_from_jpeg(samples: list[bytes]) -> dict:
    if cv2 is None or not samples:
        return {"decoded": False}
    sharp, bright, contrast, colors = [], [], [], []
    hashes = set()
    for data in samples:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharp.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        bright.append(float(gray.mean()))
        contrast.append(float(gray.std()))
        b, g, r = cv2.split(img.astype(np.float32))
        colors.append(float(np.mean(np.abs(r - g)) + np.mean(np.abs(g - b))))
        hashes.add(hash(data))
    if not sharp:
        return {"decoded": False}
    return {
        "decoded": True,
        "samples": len(sharp),
        "brightness_mean": round(statistics.fmean(bright), 2),
        "contrast_mean": round(statistics.fmean(contrast), 2),
        "sharpness_p50": round(float(np.percentile(sharp, 50)), 1),
        "sharpness_p10": round(float(np.percentile(sharp, 10)), 1),
        "colorfulness_mean": round(statistics.fmean(colors), 2),
        "duplicate_ratio": round(1 - len(hashes) / len(sharp), 3),
    }


def analyze_mcap(mcap_path: Path, sample_every: int = 20) -> dict:
    result: dict = {"file": str(mcap_path), "size_mb": round(mcap_path.stat().st_size / 1e6, 1)}

    # ---- 第一遍：所有话题的计数/字节数/时间戳 ----
    topic_stats: dict[str, dict] = {}
    with mcap_path.open("rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages():
            name = channel.topic
            st = topic_stats.setdefault(
                name, {"type": schema.name if schema else None, "count": 0, "bytes": 0, "times": []}
            )
            st["count"] += 1
            st["bytes"] += len(message.data)
            st["times"].append(message.log_time)

    duration_s = 0.0
    for st in topic_stats.values():
        if st["times"]:
            duration_s = max(duration_s, (max(st["times"]) - min(st["times"])) / 1e9)
    result["duration_s"] = round(duration_s, 2)

    topics_out = []
    for name, st in sorted(topic_stats.items()):
        count = st["count"]
        topics_out.append(
            {
                "topic": name,
                "type": st["type"],
                "count": count,
                "rate_hz": round(count / duration_s, 2) if duration_s else 0,
                "bytes_mean_kb": round(st["bytes"] / count / 1024, 1) if count else 0,
                **gap_stats(st["times"]),
            }
        )
    result["topics"] = topics_out
    result["empty_topics"] = [t["topic"] for t in topics_out if t["count"] == 0]
    result["depth_recorded"] = [
        t["topic"] for t in topics_out if "depth" in t["topic"] and t["count"] > 0
    ]

    # ---- 第二遍：解码选中话题 ----
    stamps: dict[str, list[int]] = {t: [] for t in SELECTED}
    joints = {"left": [], "right": []}
    gripper_fb = {"left": [], "right": []}
    gripper_cmd = {"left": [], "right": []}
    target_joints = {"left": [], "right": []}
    images: dict[str, dict] = {t: {"format": None, "sizes": [], "frames": [], "samples": []} for t in CAMERAS}
    status_errors = 0

    with mcap_path.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _schema, channel, _message, msg in reader.iter_decoded_messages(topics=SELECTED):
            name = channel.topic
            stamps[name].append(stamp_ns(msg))
            if name == "/hdas/feedback_arm_left":
                joints["left"].append(np.asarray(msg.position, dtype=float))
            elif name == "/hdas/feedback_arm_right":
                joints["right"].append(np.asarray(msg.position, dtype=float))
            elif name == "/hdas/feedback_gripper_left":
                gripper_fb["left"].append(float(msg.position[0]))
            elif name == "/hdas/feedback_gripper_right":
                gripper_fb["right"].append(float(msg.position[0]))
            elif name == "/motion_target/target_joint_state_arm_left":
                target_joints["left"].append((stamp_ns(msg), np.asarray(msg.position, dtype=float)))
            elif name == "/motion_target/target_joint_state_arm_right":
                target_joints["right"].append((stamp_ns(msg), np.asarray(msg.position, dtype=float)))
            elif name == "/motion_target/target_position_gripper_left":
                gripper_cmd["left"].append(float(msg.position[0]))
            elif name == "/motion_target/target_position_gripper_right":
                gripper_cmd["right"].append(float(msg.position[0]))
            elif name in CAMERAS:
                info = images[name]
                info["format"] = msg.format
                info["sizes"].append(len(msg.data))
                info["frames"].append(stamp_ns(msg))
                if len(info["frames"]) % sample_every == 0 and len(info["samples"]) < 200:
                    info["samples"].append(bytes(msg.data))
            elif name.startswith("/hdas/feedback_status"):
                # error_code == 0 表示无错误；不要把它计成错误
                status_errors += sum(1 for e in getattr(msg, "errors", []) if int(e.error_code) != 0)

    # ---- 运动范围 ----
    motion = {}
    for side, arrs in joints.items():
        if not arrs:
            continue
        a = np.stack(arrs)
        motion[side] = {
            "joint_min": np.round(a.min(0), 3).tolist(),
            "joint_max": np.round(a.max(0), 3).tolist(),
            "travel_rad": np.round(np.abs(np.diff(a, axis=0)).sum(0), 2).tolist(),
            "travel_total_rad": round(float(np.abs(np.diff(a, axis=0)).sum()), 2),
            "max_abs_velocity_rad_s": round(float(np.abs(np.diff(a, axis=0)).max() * 200), 2),
            "nan_count": int(np.isnan(a).sum()),
        }
    result["motion"] = motion

    gripper = {}
    for side in ("left", "right"):
        fb = gripper_fb[side]
        cmd = gripper_cmd[side]
        gripper[side] = {
            "fb_min": round(min(fb), 2) if fb else None,
            "fb_max": round(max(fb), 2) if fb else None,
            "fb_travel": round(float(np.abs(np.diff(fb)).sum()), 2) if len(fb) > 1 else 0,
            "cmd_min": round(min(cmd), 2) if cmd else None,
            "cmd_max": round(max(cmd), 2) if cmd else None,
            "cmd_travel": round(float(np.abs(np.diff(cmd)).sum()), 2) if len(cmd) > 1 else 0,
        }
    result["gripper"] = gripper

    # ---- 相机质量 ----
    cameras = {}
    for name, info in images.items():
        frames = np.asarray(info["frames"], dtype=np.int64)
        cameras[name] = {
            "format": info["format"],
            "count": len(frames),
            "rate_hz": round(len(frames) / duration_s, 2) if duration_s else 0,
            "bytes_mean_kb": round(statistics.fmean(info["sizes"]) / 1024, 1) if info["sizes"] else 0,
            "bytes_p99_kb": round(float(np.percentile(info["sizes"], 99)) / 1024, 1) if info["sizes"] else 0,
            **gap_stats(frames.tolist()),
            "quality": quality_from_jpeg(info["samples"]),
        }
    result["cameras"] = cameras

    # ---- 时间对齐 ----
    def arr(name: str) -> np.ndarray:
        return np.asarray(stamps.get(name, []), dtype=np.int64)

    alignment = {}
    arm_r, arm_l = arr("/hdas/feedback_arm_right"), arr("/hdas/feedback_arm_left")
    wrist_r = arr("/hdas/camera_wrist_right/color/image_raw/compressed")
    wrist_l = arr("/hdas/camera_wrist_left/color/image_raw/compressed")
    head_l = arr("/hdas/camera_head/left_raw/image_raw_color/compressed")
    head_r = arr("/hdas/camera_head/right_raw/image_raw_color/compressed")
    wr = arr("/motion_target/target_joint_state_arm_right")
    wl = arr("/motion_target/target_joint_state_arm_left")
    if len(wrist_r) and len(arm_r):
        alignment["wrist_right_vs_arm_right"] = nearest_skew_ms(wrist_r, arm_r)
    if len(wrist_l) and len(arm_l):
        alignment["wrist_left_vs_arm_left"] = nearest_skew_ms(wrist_l, arm_l)
    if len(head_l) and len(head_r):
        alignment["head_left_vs_right"] = nearest_skew_ms(head_l, head_r)
    if len(wrist_l) and len(wrist_r):
        alignment["wrist_left_vs_right"] = nearest_skew_ms(wrist_l, wrist_r)
    if len(wr) and len(arm_r):
        alignment["target_right_vs_feedback_right"] = nearest_skew_ms(wr, arm_r)
    if len(wl) and len(arm_l):
        alignment["target_left_vs_feedback_left"] = nearest_skew_ms(wl, arm_l)
    result["alignment"] = alignment

    # ---- 目标 vs 反馈跟踪误差 ----
    tracking = {}
    for side in ("left", "right"):
        tg = target_joints[side]
        fb = joints[side]
        if not tg or not fb:
            continue
        fb_stamps = np.asarray(stamps[f"/hdas/feedback_arm_{side}"], dtype=np.int64)
        fb_arr = np.stack(fb)
        errs = []
        for stamp, target in tg:
            idx = int(np.clip(np.searchsorted(fb_stamps, stamp), 0, len(fb_stamps) - 1))
            errs.append(np.abs(fb_arr[idx] - target))
        e = np.stack(errs)
        tracking[side] = {
            "err_p50_rad": round(float(np.percentile(e, 50)), 4),
            "err_p95_rad": round(float(np.percentile(e, 95)), 4),
            "err_max_rad": round(float(e.max()), 4),
            "err_p95_deg": round(float(np.degrees(np.percentile(e, 95))), 2),
        }
    result["tracking"] = tracking
    result["status_error_count"] = status_errors

    # ---- 自动标记 ----
    flags = []
    if result["empty_topics"] or not result["depth_recorded"]:
        flags.append("no_depth_stream")
    for side, g in gripper.items():
        if g["cmd_travel"] is not None and g["cmd_travel"] < 1.0:
            flags.append(f"gripper_{side}_command_static")
    for side, m in motion.items():
        if m["travel_total_rad"] < 0.5:
            flags.append(f"low_motion_{side}")
    for name, c in cameras.items():
        period = 1000.0 / c["rate_hz"] if c["rate_hz"] else None
        if c["max_ms"] and period and c["max_ms"] > 2.5 * period:
            flags.append(f"frame_gap_{Path(name).name}")
        q = c["quality"]
        if q.get("decoded") and q["sharpness_p50"] < 50:
            flags.append(f"low_sharpness_{Path(name).name}")
        if q.get("decoded") and q["duplicate_ratio"] > 0.1:
            flags.append(f"duplicate_frames_{Path(name).name}")
    for key, value in alignment.items():
        if value.get("p95_ms") is not None and value["p95_ms"] > 50:
            flags.append(f"time_skew_{key}")
    if result["status_error_count"]:
        flags.append("status_errors")
    result["flags"] = flags
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", required=True, help="bag 目录或 .mcap")
    parser.add_argument("--out", required=True, help="输出 JSON 路径")
    parser.add_argument("--sample-every", type=int, default=20, help="每 N 帧抽一张做画质分析")
    args = parser.parse_args()

    mcap = find_mcap(Path(args.bag))
    result = analyze_mcap(mcap, args.sample_every)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{mcap.name}: {result['duration_s']}s, {len(result['topics'])} topics")
    for cam, info in result["cameras"].items():
        q = info["quality"]
        print(
            f"  {cam.split('/')[-3] if '/' in cam else cam}: {info['rate_hz']} Hz, {info['format']}, "
            f"gap p99={info['p99_ms']}ms max={info['max_ms']}ms, "
            f"sharp_p50={q.get('sharpness_p50')} dup={q.get('duplicate_ratio')}"
        )
    print("  gripper:", result["gripper"])
    print("  flags:", result["flags"])
    print("  ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
