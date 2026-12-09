#!/usr/bin/env python3
"""把星海图 data_collection 的 mcap 转成 LeRobot 数据集。

字段内容和顺序由 YAML 配置决定（``--config``）：
    configs/g05.yaml   官方 OpenGalaxea G0.5 R1 Pro 布局（16 维 + 3 路相机，默认推荐）
    configs/full.yaml  双臂 + 夹爪 + 腿部 + 全部 4 路相机（20 维）

核心是时间对齐：
    1. 以固定 fps 生成时间栅格 t_k（起点=所有必需流的最晚首帧，终点=最早末帧）；
    2. 本体状态：对 200 Hz feedback 做线性插值；
    3. 动作：对 target_joint_state（200 Hz）与 target_position_gripper（30 Hz）做零阶保持；
    4. 图像：取时间最近的一帧，偏差超过 --max-image-age-ms 就丢弃该帧；
    5. 任一必需流缺失/超时就丢帧，并在 conversion_report.json 记录原因。

用法：
    # 官方 G0.5 布局（16 维 + 3 路相机）
    python mcap_to_lerobot.py --config configs/g05.yaml \
        --bag <bag目录> --out ~/data/r1pro_g05 --format v3.0 \
        --repo-id local/r1pro_g05 --fps 15 --task "pick and place"

    # 完整布局（20 维 + 4 路相机）
    python mcap_to_lerobot.py --config configs/full.yaml \
        --bag <bag目录> --out ~/data/r1pro_full --format v3.0 \
        --repo-id local/r1pro_full --fps 15 --task "pick and place"

    # 只导出 npy + jpg，便于先检查（不需要 lerobot）
    python mcap_to_lerobot.py --config configs/g05.yaml \
        --bag <bag目录> --out out/r1pro_ep1 --format raw --limit-frames 200

不传 ``--config`` 时保持旧行为：默认 20 维 + 4 路相机，可用
``--images`` / ``--no-torso`` / ``--g05`` 调整。

v2.1 数据集不在本脚本里，用 mcap_to_lerobot_v21.py（需要 datasets<=3.6 环境）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from conversion_config import (
    IMAGE_TOPICS,
    config_from_flags,
    load_config,
)

# 物理流 -> mcap 话题
STATE_TOPICS = {
    "arm_left": "/hdas/feedback_arm_left",
    "arm_right": "/hdas/feedback_arm_right",
    "gripper_left": "/hdas/feedback_gripper_left",
    "gripper_right": "/hdas/feedback_gripper_right",
    "torso": "/hdas/feedback_torso",
}
ACTION_TOPICS = {
    "arm_left": "/motion_target/target_joint_state_arm_left",
    "arm_right": "/motion_target/target_joint_state_arm_right",
    "gripper_left": "/motion_target/target_position_gripper_left",
    "gripper_right": "/motion_target/target_position_gripper_right",
    "torso": "/motion_target/target_joint_state_torso",
}

_H264_DECODERS: dict[str, object] = {}


def _resize_max_width(img: np.ndarray, max_width: int) -> np.ndarray:
    if not max_width or img.shape[1] <= max_width:
        return img
    import cv2

    scale = max_width / img.shape[1]
    width = max_width - max_width % 2
    height = int(round(img.shape[0] * scale))
    height -= height % 2
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _decode_jpeg(payload: bytes, max_width: int = 0) -> np.ndarray | None:
    import cv2

    img = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None else _resize_max_width(img, max_width)


def _decode_h264(key: str, data: bytes, max_width: int = 0) -> bytes | None:
    """把头部 h264 包解成 JPEG 字节；首个关键帧之前没有 SPS/PPS，只能跳过。"""
    try:
        import av
        import cv2
    except ImportError as exc:
        raise SystemExit("头部 h264 需要 av 和 cv2：pip install av opencv-python-headless") from exc
    ctx = _H264_DECODERS.get(key)
    if ctx is None:
        ctx = av.CodecContext.create("h264", "r")
        _H264_DECODERS[key] = ctx
    try:
        frames = ctx.decode(av.Packet(data))
    except Exception:
        _H264_DECODERS.pop(key, None)
        return None
    if not frames:
        return None
    frame = frames[-1].to_ndarray(format="bgr24")
    frame = _resize_max_width(frame, max_width)
    ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return jpg.tobytes() if ok else None


def find_mcap(path: Path) -> Path:
    if path.is_file():
        return path
    files = sorted(path.rglob("*.mcap"))
    if not files:
        raise FileNotFoundError(f"{path} 下没有 .mcap")
    return files[0]


def stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def load_streams(mcap_path: Path, layout, image_max_width: int = 0):
    """按配置读取需要的 state/action 流和相机；未用到的流不读。"""
    state_streams = layout.state_streams
    action_streams = layout.action_streams
    camera_sources = [cam.source for cam in layout.cameras]

    topic_map: dict[str, tuple[str, str]] = {}
    for stream in state_streams:
        topic_map[STATE_TOPICS[stream]] = ("state", stream)
    for stream in action_streams:
        topic_map[ACTION_TOPICS[stream]] = ("action", stream)
    image_topic_map = {IMAGE_TOPICS[source]: source for source in camera_sources}

    selected = list(topic_map) + list(image_topic_map)
    data = {
        "state": {stream: {"t": [], "q": []} for stream in state_streams},
        "action": {stream: {"t": [], "q": []} for stream in action_streams},
        "image": {source: {"t": [], "data": [], "format": None} for source in camera_sources},
    }

    with mcap_path.open("rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _schema, channel, _message, msg in reader.iter_decoded_messages(topics=selected):
            name = channel.topic
            t = stamp_ns(msg)

            hit = topic_map.get(name)
            if hit is not None:
                group, stream = hit
                data[group][stream]["t"].append(t)
                data[group][stream]["q"].append(
                    np.asarray(getattr(msg, "position", ()), dtype=np.float64).reshape(-1)
                )
                continue

            image_source = image_topic_map.get(name)
            if image_source is not None:
                payload = bytes(msg.data)
                fmt = (msg.format or "").lower()
                if "h264" in fmt or "hevc" in fmt:
                    payload = _decode_h264(image_source, payload, image_max_width)
                    if payload is None:
                        continue
                    fmt = "jpeg"
                data["image"][image_source]["t"].append(t)
                data["image"][image_source]["data"].append(payload)
                data["image"][image_source]["format"] = fmt

    for group in ("state", "action"):
        for stream in data[group]:
            item = data[group][stream]
            item["t"] = np.asarray(item["t"], dtype=np.int64)
            item["q"] = np.asarray(item["q"], dtype=np.float64)
    for source in camera_sources:
        data["image"][source]["t"] = np.asarray(data["image"][source]["t"], dtype=np.int64)
    return data


def interp(stream: dict, t: int, max_gap_ns: int):
    times = stream["t"]
    if len(times) == 0:
        return None
    i = int(np.searchsorted(times, t))
    if i == 0:
        return stream["q"][0] if abs(int(times[0]) - t) <= max_gap_ns else None
    if i >= len(times):
        return stream["q"][-1] if abs(t - int(times[-1])) <= max_gap_ns else None
    t0, t1 = int(times[i - 1]), int(times[i])
    if t1 - t0 > max_gap_ns:
        return None
    w = (t - t0) / max(1, t1 - t0)
    return stream["q"][i - 1] * (1 - w) + stream["q"][i] * w


def zoh(stream: dict, t: int, max_age_ns: int):
    times = stream["t"]
    if len(times) == 0:
        return None
    i = int(np.searchsorted(times, t, side="right")) - 1
    if i < 0 or t - int(times[i]) > max_age_ns:
        return None
    return stream["q"][i]


def nearest_image(stream: dict, t: int, max_age_ns: int):
    times = stream["t"]
    if len(times) == 0:
        return None
    i = int(np.searchsorted(times, t))
    if i == 0:
        idx = 0
    elif i >= len(times):
        idx = len(times) - 1
    else:
        idx = i - 1 if abs(int(times[i - 1]) - t) <= abs(int(times[i]) - t) else i
    skew = int(times[idx]) - t
    if abs(skew) > max_age_ns:
        return None
    return idx, skew


def _vector_from_fields(fields, values: dict[str, np.ndarray]) -> np.ndarray:
    parts: list[float] = []
    for field in fields:
        vector = values[field.stream]
        for index in field.indices:
            if index >= len(vector):
                raise RuntimeError(
                    f"{field.source} 只有 {len(vector)} 维，配置引用了下标 {index}；"
                    "请检查配置文件或 mcap 中的消息维度"
                )
            parts.append(float(vector[index]))
    return np.asarray(parts, dtype=np.float32)


def build_frames(data, args):
    layout = args.layout
    starts, ends = [], []
    for group, streams in (("state", layout.state_streams), ("action", layout.action_streams)):
        for stream in streams:
            times = data[group][stream]["t"]
            if len(times):
                starts.append(int(times[0]))
                ends.append(int(times[-1]))
    for camera in layout.cameras:
        times = data["image"][camera.source]["t"]
        if len(times):
            starts.append(int(times[0]))
            ends.append(int(times[-1]))
    if not starts:
        raise RuntimeError("没有可用的状态/动作流")

    start, end = max(starts), min(ends)
    period = int(1e9 / args.fps)
    total = int((end - start) // period) + 1
    if args.limit_frames:
        total = min(total, args.limit_frames)

    max_state_gap = int(args.max_state_gap_ms * 1e6)
    max_image_age = int(args.max_image_age_ms * 1e6)
    max_target_age = int(args.max_target_age_ms * 1e6)

    frames = []
    drops = {"state": 0, "action": 0, "image": 0}
    image_skew = {camera.source: [] for camera in layout.cameras}

    for k in range(total):
        t = start + k * period

        state_values: dict[str, np.ndarray] = {}
        for stream in layout.state_streams:
            value = interp(data["state"][stream], t, max_state_gap)
            if value is None:
                drops["state"] += 1
                break
            state_values[stream] = value
        else:
            action_values: dict[str, np.ndarray] = {}
            for stream in layout.action_streams:
                value = zoh(data["action"][stream], t, max_target_age)
                if value is None:
                    drops["action"] += 1
                    break
                action_values[stream] = value
            else:
                images = {}
                for camera in layout.cameras:
                    hit = nearest_image(data["image"][camera.source], t, max_image_age)
                    if hit is None:
                        images = {}
                        break
                    idx, skew = hit
                    images[camera.source] = idx
                    image_skew[camera.source].append(skew / 1e6)
                if not images and layout.cameras:
                    drops["image"] += 1
                    continue

                frames.append(
                    {
                        "t": t,
                        "state": _vector_from_fields(layout.state, state_values),
                        "action": _vector_from_fields(layout.action, action_values),
                        "images": images,
                    }
                )

    report = {
        "fps": args.fps,
        "grid_frames": total,
        "kept_frames": len(frames),
        "dropped": drops,
        "start_ns": start,
        "end_ns": end,
        "duration_s": round((end - start) / 1e9, 2),
        "state_keys": list(layout.state_names),
        "action_keys": list(layout.action_names),
        "cameras": [
            {"source": camera.source, "name": camera.name} for camera in layout.cameras
        ],
        "image_skew_ms": {
            key: {
                "p50": round(float(np.percentile(v, 50)), 2) if v else None,
                "p95": round(float(np.percentile(v, 95)), 2) if v else None,
                "max_abs": round(float(max(abs(x) for x in v)), 2) if v else None,
            }
            for key, v in image_skew.items()
        },
    }
    if layout.path:
        report["config"] = layout.path
    return frames, report


def write_raw(out: Path, frames, report, data, args):
    layout = args.layout
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "state.npy", np.stack([fr["state"] for fr in frames]))
    np.save(out / "action.npy", np.stack([fr["action"] for fr in frames]))
    np.save(out / "timestamps_ns.npy", np.asarray([fr["t"] for fr in frames], dtype=np.int64))

    for camera in layout.cameras:
        cam_dir = out / "images" / camera.name
        cam_dir.mkdir(parents=True, exist_ok=True)
        for i, fr in enumerate(frames):
            payload = data["image"][camera.source]["data"][fr["images"][camera.source]]
            if args.image_max_width:
                import cv2

                img = _decode_jpeg(payload, args.image_max_width)
                ok, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                payload = jpg.tobytes() if ok else payload
            (cam_dir / f"{i:06d}.jpg").write_bytes(payload)

    meta = dict(report)
    meta["bag"] = str(args.bag)
    meta["backend"] = "raw"
    meta["images"] = [camera.name for camera in layout.cameras]
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _make_rgb_encoder(codec: str):
    from lerobot.configs.video import RGBEncoderConfig

    if codec in ("h264", "hevc"):
        return RGBEncoderConfig(vcodec=codec, pix_fmt="yuv420p", g=2, crf=23, preset="veryfast")
    return RGBEncoderConfig(vcodec=codec, pix_fmt="yuv420p", g=2)


def write_lerobot(out: Path, episodes: list[dict], args):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise SystemExit("需要 lerobot：pip install lerobot[dataset]（或本地源码 pip install -e）") from exc
    import cv2

    layout = args.layout
    first = episodes[0]
    state_keys = first["report"]["state_keys"]
    action_keys = first["report"]["action_keys"]

    features = {
        "observation.state": {"dtype": "float32", "shape": (len(state_keys),), "names": state_keys},
        "action": {"dtype": "float32", "shape": (len(action_keys),), "names": action_keys},
    }
    for camera in layout.cameras:
        raw_format = (first["data"]["image"][camera.source]["format"] or "").lower()
        if "h264" in raw_format:
            raise SystemExit(f"{camera.source} 仍是 h264，无法写入 LeRobot")
        if not first["frames"]:
            raise SystemExit("没有可用帧")
        payload = first["data"]["image"][camera.source]["data"][
            first["frames"][0]["images"][camera.source]
        ]
        sample = _decode_jpeg(payload, args.image_max_width)
        features[f"observation.images.{camera.name}"] = {
            "dtype": "video" if args.videos else "image",
            "shape": (sample.shape[0], sample.shape[1], 3),
            "names": ["height", "width", "channels"],
        }

    create_kwargs = {}
    if args.videos and args.video_codec:
        create_kwargs["rgb_encoder"] = _make_rgb_encoder(args.video_codec)
    if args.video_files_size_mb > 0:
        create_kwargs["video_files_size_in_mb"] = args.video_files_size_mb

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=out,
        robot_type=layout.robot_type,
        use_videos=args.videos,
        **create_kwargs,
    )

    for episode in episodes:
        data, frames = episode["data"], episode["frames"]
        for i, fr in enumerate(frames):
            frame = {
                "observation.state": fr["state"],
                "action": fr["action"],
                "task": args.task,
            }
            for camera in layout.cameras:
                payload = data["image"][camera.source]["data"][fr["images"][camera.source]]
                bgr = _decode_jpeg(payload, args.image_max_width)
                if bgr is None:
                    raise RuntimeError(
                        f"{episode['name']} 第 {i} 帧 {camera.source} JPEG 解码失败"
                    )
                frame[f"observation.images.{camera.name}"] = cv2.cvtColor(
                    bgr, cv2.COLOR_BGR2RGB
                )
            dataset.add_frame(frame)
        dataset.save_episode()

    dataset.finalize()

    summary = {
        "format": "v3.0",
        "repo_id": args.repo_id,
        "fps": args.fps,
        "config": layout.path,
        "episodes": [
            {
                "name": ep["name"],
                "kept_frames": len(ep["frames"]),
                "grid_frames": ep["report"]["grid_frames"],
                "dropped": ep["report"]["dropped"],
                "duration_s": ep["report"]["duration_s"],
            }
            for ep in episodes
        ],
        "features": list(features),
    }
    (Path(out) / "conversion_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def load_episodes(bags: list[str], args) -> list[dict]:
    """读 mcap 并按固定 fps 重建时间轴；mcap_to_lerobot_v21.py 也复用这里。"""
    episodes = []
    for bag in bags:
        mcap = find_mcap(Path(bag))
        data = load_streams(mcap, args.layout, args.image_max_width)
        frames, report = build_frames(data, args)
        report["bag"] = str(mcap)
        episodes.append(
            {
                "name": mcap.parent.name if mcap.parent.name else mcap.stem,
                "data": data,
                "frames": frames,
                "report": report,
            }
        )
    return episodes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bag", action="append", required=True, help="可重复传入多个 bag（多 episode）")
    parser.add_argument("--out", required=True)
    parser.add_argument("--format", choices=["raw", "v3.0"], default="v3.0")
    parser.add_argument("--backend", choices=["raw", "v3.0", "lerobot"], help=argparse.SUPPRESS)
    parser.add_argument("--repo-id", default="local/r1pro_episode")
    parser.add_argument(
        "--config",
        type=Path,
        help="布局配置（YAML），如 configs/g05.yaml / configs/full.yaml；不传则用旧参数",
    )
    parser.add_argument("--fps", type=int, default=None, help="默认取配置；无配置时 15")
    parser.add_argument("--task", default="teleoperation episode")
    parser.add_argument(
        "--images",
        default="all",
        help="旧参数（无 --config 时生效）：all/both/wrist_right/wrist_left/head_left/head_right/none",
    )
    parser.add_argument(
        "--g05",
        action="store_true",
        help="旧参数：等价于 configs/g05.yaml（16 维 + 官方相机名）",
    )
    parser.add_argument(
        "--image-max-width",
        type=int,
        default=0,
        help="保存前按宽度等比缩小（0=原始；推荐 640，腕部 640x360、头部 640x512）",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--use-videos", dest="videos", action="store_true", help="编码成 mp4（默认开启）")
    group.add_argument("--no-videos", dest="videos", action="store_false", help="存为逐帧 image")
    parser.set_defaults(videos=True)
    parser.add_argument(
        "--video-codec",
        default="h264",
        choices=["h264", "hevc", "libsvtav1"],
        help="v3.0 视频编码器；默认 h264 兼容性最好",
    )
    parser.add_argument(
        "--video-files-size-mb",
        type=int,
        default=0,
        help="v3.0 单个视频文件上限（MB）；0=LeRobot 默认 200，设为 1 可强制每 episode 一个文件",
    )
    torso = parser.add_mutually_exclusive_group()
    torso.add_argument("--include-torso", dest="include_torso", action="store_true", help="旧参数：包含 4 维躯干（默认）")
    torso.add_argument("--no-torso", dest="include_torso", action="store_false", help="旧参数：不包含躯干")
    parser.set_defaults(include_torso=True)
    parser.add_argument("--max-image-age-ms", type=float, default=50.0)
    parser.add_argument("--max-state-gap-ms", type=float, default=50.0)
    parser.add_argument("--max-target-age-ms", type=float, default=100.0)
    parser.add_argument("--limit-frames", type=int, default=0)
    args = parser.parse_args()
    if args.backend:
        args.format = "v3.0" if args.backend == "lerobot" else args.backend

    if args.config:
        if args.g05:
            parser.error("--config 与 --g05 不能同时使用")
        try:
            layout = load_config(args.config)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        args.fps = args.fps or layout.fps
    else:
        try:
            layout = config_from_flags(args)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        args.fps = args.fps or 15
    args.layout = layout
    args.images = [camera.source for camera in layout.cameras]

    episodes = load_episodes(args.bag, args)

    out = Path(args.out)
    if args.format == "raw":
        for episode in episodes:
            write_raw(out / episode["name"], episode["frames"], episode["report"], episode["data"], args)
        summary = {
            "format": "raw",
            "fps": args.fps,
            "config": layout.path,
            "images": [camera.name for camera in layout.cameras],
            "episodes": [
                {
                    "name": ep["name"],
                    "kept_frames": len(ep["frames"]),
                    "grid_frames": ep["report"]["grid_frames"],
                    "dropped": ep["report"]["dropped"],
                    "duration_s": ep["report"]["duration_s"],
                    "image_skew_ms": ep["report"]["image_skew_ms"],
                }
                for ep in episodes
            ],
        }
        out.mkdir(parents=True, exist_ok=True)
        (out / "conversion_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    elif args.format == "v3.0":
        summary = write_lerobot(out, episodes, args)
    else:
        raise SystemExit(f"未知 --format：{args.format}；v2.1 请用 mcap_to_lerobot_v21.py")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all(ep["frames"] for ep in episodes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
