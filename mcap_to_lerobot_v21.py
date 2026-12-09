"""把星海图 data_collection 的 mcap 转成 LeRobot v2.1 数据集（手写 parquet，不走 lerobot）。

和 mcap_to_lerobot.py（v3.0）共用时间对齐和布局配置，区别只在落盘：
    - 本脚本自己写 parquet + meta/*.jsonl + mp4，所以必须在 datasets<=3.6 的环境跑；
    - v3.0 走 lerobot 的 LeRobotDataset API，脚本见 mcap_to_lerobot.py。

数据集格式：data/chunk-000/episode_XXXXXX.parquet + meta/{info,episodes,tasks,episodes_stats}

用法：
    python mcap_to_lerobot_v21.py --config configs/g05.yaml \
        --bag <bag目录> --out ~/data/r1pro_v21 --task "pick and place" --image-max-width 640
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from conversion_config import config_from_flags, load_config
from mcap_to_lerobot import _decode_jpeg, load_episodes


def _array_stats(arr: np.ndarray) -> dict:
    if arr.ndim == 1:
        return {
            "min": [float(arr.min())],
            "max": [float(arr.max())],
            "mean": [float(arr.mean())],
            "std": [float(arr.std())],
            "count": [int(arr.shape[0])],
        }
    return {
        "min": np.min(arr, axis=0).tolist(),
        "max": np.max(arr, axis=0).tolist(),
        "mean": np.mean(arr, axis=0).tolist(),
        "std": np.std(arr, axis=0).tolist(),
        "count": [int(arr.shape[0])],
    }


def _image_stats(images: list[np.ndarray]) -> dict:
    """对齐 LeRobot v2.1 compute_episode_stats：采样、降采样、归一化到 0-1。"""
    if not images:
        z = [0.0, 0.0, 0.0]
        return {"min": z, "max": z, "mean": z, "std": z, "count": [0]}
    idx = np.round(np.linspace(0, len(images) - 1, min(len(images), 100))).astype(int)
    sampled = []
    for i in idx:
        img = images[i]
        h, w = img.shape[:2]
        factor = max(1, int(max(h, w) / 150))
        sampled.append(img[::factor, ::factor].astype(np.float32) / 255.0)
    arr = np.stack(sampled)  # (N,H,W,3)
    stats = _array_stats(arr.reshape(-1, 3))
    # v2.1 图像统计 shape 为 (3,1,1)
    return {k: ([[[v[c]]] for c in range(3)] if k != "count" else v) for k, v in stats.items()}


def write_v21(out: Path, episodes: list[dict], args):
    """手写 LeRobot v2.1 目录：parquet + meta/info.json + jsonl，图片内嵌 parquet。"""
    try:
        import datasets
        from PIL import Image
    except ImportError as exc:
        raise SystemExit("v2.1 需要 datasets 和 pillow：pip install 'datasets<=3.6.0' pillow") from exc
    major = int(datasets.__version__.split(".")[0])
    if major >= 4:
        raise SystemExit(
            f"当前 datasets={datasets.__version__}；v2.1 的 parquet 元数据必须由 datasets<=3.6 写入，"
            "否则 lerobot 0.3.x 读取会报 Feature type 'List' not found。"
            "请在 lerobot 0.3.3 环境中运行：pip install datasets==3.6.0"
        )
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)

    first = episodes[0]
    state_keys = first["report"]["state_keys"]
    action_keys = first["report"]["action_keys"]
    camera_specs = args.layout.cameras

    samples = {}
    if first["frames"]:
        for camera in camera_specs:
            payload = first["data"]["image"][camera.source]["data"][
                first["frames"][0]["images"][camera.source]
            ]
            bgr = _decode_jpeg(payload, args.image_max_width)
            samples[camera.source] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    features = {
        "observation.state": {"dtype": "float32", "shape": [len(state_keys)], "names": state_keys},
        "action": {"dtype": "float32", "shape": [len(action_keys)], "names": action_keys},
    }
    for camera in camera_specs:
        sample = samples[camera.source]
        entry = {
            "dtype": "video" if args.videos else "image",
            "shape": [sample.shape[0], sample.shape[1], 3],
            "names": ["height", "width", "channels"],
        }
        if args.videos:
            entry["info"] = {
                "video.height": sample.shape[0],
                "video.width": sample.shape[1],
                "video.codec": "mpeg4",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": args.fps,
                "video.channels": 3,
                "video.has_audio": False,
            }
        features[f"observation.images.{camera.name}"] = entry
    features.update(
        {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }
    )

    hf_features = datasets.Features(
        {
            "observation.state": datasets.Sequence(datasets.Value("float32"), length=len(state_keys)),
            "action": datasets.Sequence(datasets.Value("float32"), length=len(action_keys)),
            **({} if args.videos else {f"observation.images.{cam.name}": datasets.Image() for cam in camera_specs}),
            "timestamp": datasets.Value("float32"),
            "frame_index": datasets.Value("int64"),
            "episode_index": datasets.Value("int64"),
            "index": datasets.Value("int64"),
            "task_index": datasets.Value("int64"),
        }
    )

    episodes_meta = []
    episodes_stats = []
    total_frames = 0
    total_videos = 0
    global_index = 0

    for ep_i, episode in enumerate(episodes):
        frames = episode["frames"]
        if not frames:
            continue
        rows = {
            "observation.state": [fr["state"].tolist() for fr in frames],
            "action": [fr["action"].tolist() for fr in frames],
            "timestamp": [np.float32(i / args.fps) for i in range(len(frames))],
            "frame_index": list(range(len(frames))),
            "episode_index": [ep_i] * len(frames),
            "index": list(range(global_index, global_index + len(frames))),
            "task_index": [0] * len(frames),
        }
        decoded = {camera.source: [] for camera in camera_specs}
        for fr in frames:
            for camera in camera_specs:
                payload = episode["data"]["image"][camera.source]["data"][
                    fr["images"][camera.source]
                ]
                bgr = _decode_jpeg(payload, args.image_max_width)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if not args.videos:
                    rows.setdefault(f"observation.images.{camera.name}", []).append(
                        Image.fromarray(rgb)
                    )
                decoded[camera.source].append(rgb)

        if args.videos:
            for camera in camera_specs:
                rel_video = (
                    f"videos/chunk-{ep_i // 1000:03d}/observation.images.{camera.name}"
                    f"/episode_{ep_i:06d}.mp4"
                )
                video_path = out / rel_video
                video_path.parent.mkdir(parents=True, exist_ok=True)
                frames_rgb = decoded[camera.source]
                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    float(args.fps),
                    (frames_rgb[0].shape[1], frames_rgb[0].shape[0]),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"无法创建视频：{video_path}")
                for rgb in frames_rgb:
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                writer.release()
                total_videos += 1

        ds = datasets.Dataset.from_dict(rows, features=hf_features)
        rel = f"data/chunk-{ep_i // 1000:03d}/episode_{ep_i:06d}.parquet"
        parquet_path = out / rel
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        ds.to_parquet(str(parquet_path))

        stats = {
            "observation.state": _array_stats(np.stack([fr["state"] for fr in frames])),
            "action": _array_stats(np.stack([fr["action"] for fr in frames])),
            "timestamp": _array_stats(np.asarray(rows["timestamp"], dtype=np.float32)),
            "frame_index": _array_stats(np.asarray(rows["frame_index"], dtype=np.int64)),
            "episode_index": _array_stats(np.asarray(rows["episode_index"], dtype=np.int64)),
            "index": _array_stats(np.asarray(rows["index"], dtype=np.int64)),
            "task_index": _array_stats(np.asarray(rows["task_index"], dtype=np.int64)),
        }
        for camera in camera_specs:
            stats[f"observation.images.{camera.name}"] = _image_stats(decoded[camera.source])

        episodes_meta.append({"episode_index": ep_i, "tasks": [args.task], "length": len(frames)})
        episodes_stats.append({"episode_index": ep_i, "stats": stats})
        total_frames += len(frames)
        global_index += len(frames)

    info = {
        "codebase_version": "v2.1",
        "robot_type": args.layout.robot_type,
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": 1,
        "total_videos": total_videos,
        "total_chunks": (len(episodes_meta) - 1) // 1000 + 1 if episodes_meta else 0,
        "chunks_size": 1000,
        "fps": args.fps,
        "splits": {"train": f"0:{len(episodes_meta)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
            if args.videos
            else None
        ),
        "features": features,
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=4), encoding="utf-8")
    with (out / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"task_index": 0, "task": args.task}, ensure_ascii=False) + "\n")
    with (out / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for item in episodes_meta:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (out / "meta" / "episodes_stats.jsonl").open("w", encoding="utf-8") as f:
        for item in episodes_stats:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return {
        "format": "v2.1",
        "fps": args.fps,
        "config": args.layout.path,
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


def main() -> int:
    parser = argparse.ArgumentParser(description="mcap -> LeRobot v2.1（需要 datasets<=3.6 环境）")
    parser.add_argument("--bag", action="append", required=True, help="可重复传入多个 bag（多 episode）")
    parser.add_argument("--out", required=True)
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
        help="all（双腕+头部左右）/both（双腕）/wrist_right/wrist_left/head_left/head_right/none",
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
    torso = parser.add_mutually_exclusive_group()
    torso.add_argument("--include-torso", dest="include_torso", action="store_true", help="包含 4 维躯干（默认）")
    torso.add_argument("--no-torso", dest="include_torso", action="store_false", help="不包含躯干")
    parser.set_defaults(include_torso=True)
    parser.add_argument("--max-image-age-ms", type=float, default=50.0)
    parser.add_argument("--max-state-gap-ms", type=float, default=50.0)
    parser.add_argument("--max-target-age-ms", type=float, default=100.0)
    parser.add_argument("--limit-frames", type=int, default=0)
    args = parser.parse_args()

    if args.config:
        try:
            layout = load_config(args.config)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        args.fps = args.fps or layout.fps
    else:
        try:
            layout = config_from_flags(args, allow_g05=False)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        args.fps = args.fps or 15
    args.layout = layout

    episodes = load_episodes(args.bag, args)
    summary = write_v21(Path(args.out), episodes, args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if all(ep["frames"] for ep in episodes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
