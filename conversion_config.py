"""转换布局配置：自定义 state/action 的内容、顺序和相机映射。

配置文件是 YAML，示例见 ``configs/g05.yaml``（默认对齐官方 G0.5 训练格式）
和 ``configs/full.yaml``（双臂 + 夹爪 + 腿部 + 全部 4 路相机）。

支持的字段来源（``source``）：

===============  ==================================================
source           含义
===============  ==================================================
``arm_left``     左臂 7 关节，话题 ``/hdas/feedback_arm_left``
``arm_right``    右臂 7 关节
``gripper_left`` 左夹爪 1 维
``gripper_right``右夹爪 1 维
``torso``        躯干 4 关节（``/hdas/feedback_torso``）
``legs``         腿部 4 关节（同一个 feedback_torso，命名 leg_joint*）
===============  ==================================================

每个分组还可以写 ``indices``（选取/重排关节下标）和 ``names``（自定义输出名）。
``action`` 省略时与 ``state`` 完全一致（只是换成 ``/motion_target/...`` 话题）。
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# 不传 --config 时默认使用的配置（官方 G0.5 布局）
DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "g05.yaml"

# 显式出现这些旧参数时，走旧的 --images/--g05/--no-torso 逻辑，不套默认配置
LEGACY_FLAGS = ("--images", "--g05", "--no-torso", "--include-torso")

# 相机源 -> mcap 话题
IMAGE_TOPICS = {
    "wrist_left": "/hdas/camera_wrist_left/color/image_raw/compressed",
    "wrist_right": "/hdas/camera_wrist_right/color/image_raw/compressed",
    "head_left": "/hdas/camera_head/left_raw/image_raw_color/compressed",
    "head_right": "/hdas/camera_head/right_raw/image_raw_color/compressed",
}

# 官方 G0.5 相机槽名称
G05_CAMERA_NAMES = {
    "head_left": "head_rgb",
    "wrist_left": "left_wrist_rgb",
    "wrist_right": "right_wrist_rgb",
}
G05_CAMERA_ORDER = ("head_left", "wrist_left", "wrist_right")


@dataclass(frozen=True)
class SourceSpec:
    """一个数据来源的物理流、维度和默认字段名。"""

    stream: str
    count: int
    names: tuple[str, ...]


def _arm_names(side: str) -> tuple[str, ...]:
    return tuple(f"{side}_arm_joint{i}.pos" for i in range(1, 8))


SOURCE_SPECS = {
    "arm_left": SourceSpec("arm_left", 7, _arm_names("left")),
    "arm_right": SourceSpec("arm_right", 7, _arm_names("right")),
    "gripper_left": SourceSpec("gripper_left", 1, ("left_gripper.pos",)),
    "gripper_right": SourceSpec("gripper_right", 1, ("right_gripper.pos",)),
    "torso": SourceSpec("torso", 4, tuple(f"torso_joint{i}.pos" for i in range(1, 5))),
    # 腿部就是 /hdas/feedback_torso 的 0-3 号关节，单独起名便于训练配置引用。
    "legs": SourceSpec("torso", 4, tuple(f"leg_joint{i}.pos" for i in range(1, 5))),
}


@dataclass(frozen=True)
class FieldSpec:
    """state/action 向量中的一段。"""

    source: str
    stream: str
    indices: tuple[int, ...]
    names: tuple[str, ...]


@dataclass(frozen=True)
class CameraSpec:
    """一路相机：source 是 mcap 相机源，name 是 LeRobot 的 observation.images.<name>。"""

    source: str
    name: str


@dataclass(frozen=True)
class ConversionConfig:
    state: tuple[FieldSpec, ...]
    action: tuple[FieldSpec, ...]
    cameras: tuple[CameraSpec, ...]
    fps: int = 15
    robot_type: str = "galaxea_r1pro"
    path: str | None = None

    @property
    def state_streams(self) -> tuple[str, ...]:
        return _unique(f.stream for f in self.state)

    @property
    def action_streams(self) -> tuple[str, ...]:
        return _unique(f.stream for f in self.action)

    @property
    def state_names(self) -> tuple[str, ...]:
        return tuple(name for f in self.state for name in f.names)

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(name for f in self.action for name in f.names)


def _unique(values) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _parse_field(entry: Any, where: str, seen: set[str]) -> FieldSpec:
    if isinstance(entry, str):
        raw: dict[str, Any] = {"source": entry}
    elif isinstance(entry, dict):
        raw = dict(entry)
    else:
        raise ValueError(f"{where}: 每一项应为字符串或 mapping，收到 {entry!r}")

    unknown = set(raw) - {"source", "indices", "names"}
    if unknown:
        raise ValueError(f"{where}: 不支持的键 {sorted(unknown)}（可用 source/indices/names）")

    source = raw.get("source")
    spec = SOURCE_SPECS.get(source)
    if spec is None:
        raise ValueError(
            f"{where}: 未知 source {source!r}，可用：{', '.join(SOURCE_SPECS)}"
        )

    indices = raw.get("indices")
    if indices is None:
        indices = list(range(spec.count))
    if not isinstance(indices, (list, tuple)) or not indices:
        raise ValueError(f"{where}: indices 必须是非空列表")
    parsed_indices: list[int] = []
    for index in indices:
        if not isinstance(index, int):
            raise ValueError(f"{where}: indices 必须是整数，收到 {index!r}")
        if not 0 <= index < spec.count:
            raise ValueError(
                f"{where}: indices 超出范围，{source} 只有 {spec.count} 维（0..{spec.count - 1}）"
            )
        parsed_indices.append(index)

    names = raw.get("names")
    if names is None:
        names = [spec.names[i] for i in parsed_indices]
    if not isinstance(names, (list, tuple)) or len(names) != len(parsed_indices):
        raise ValueError(f"{where}: names 必须是长度 {len(parsed_indices)} 的列表")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: names 必须是非空字符串，收到 {name!r}")
        if name in seen:
            raise ValueError(f"{where}: 字段名重复 {name!r}")
        if any(ch.isspace() for ch in name):
            raise ValueError(f"{where}: 字段名不能含空白：{name!r}")
        seen.add(name)

    return FieldSpec(
        source=source,
        stream=spec.stream,
        indices=tuple(parsed_indices),
        names=tuple(names),
    )


def _parse_vector(value: Any, where: str) -> tuple[FieldSpec, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{where} 必须是非空列表")
    seen: set[str] = set()
    fields = tuple(
        _parse_field(entry, f"{where}[{i}]", seen) for i, entry in enumerate(value)
    )
    if not fields:
        raise ValueError(f"{where} 不能为空")
    return fields


_CAMERA_NAME = re.compile(r"^[A-Za-z0-9_]+$")


def _parse_camera(entry: Any, where: str, seen: set[str]) -> CameraSpec:
    if isinstance(entry, str):
        raw: dict[str, Any] = {"source": entry}
    elif isinstance(entry, dict):
        raw = dict(entry)
    else:
        raise ValueError(f"{where}: 每一项应为字符串或 mapping，收到 {entry!r}")

    unknown = set(raw) - {"source", "name"}
    if unknown:
        raise ValueError(f"{where}: 不支持的键 {sorted(unknown)}（可用 source/name）")

    source = raw.get("source")
    if source not in IMAGE_TOPICS:
        raise ValueError(
            f"{where}: 未知相机 {source!r}，可用：{', '.join(IMAGE_TOPICS)}"
        )
    name = raw.get("name", source)
    if not isinstance(name, str) or not _CAMERA_NAME.match(name):
        raise ValueError(
            f"{where}: name 只能包含字母/数字/下划线（会拼成 observation.images.<name>），收到 {name!r}"
        )
    if name in seen:
        raise ValueError(f"{where}: 相机输出名重复 {name!r}")
    seen.add(name)
    return CameraSpec(source=source, name=name)


def load_config(path: str | Path) -> ConversionConfig:
    """读取并校验 YAML 配置。"""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ValueError(f"配置文件不存在：{config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} 顶层必须是 mapping")

    unknown = set(raw) - {"fps", "robot_type", "state", "action", "cameras"}
    if unknown:
        raise ValueError(
            f"{config_path}: 不支持的顶层键 {sorted(unknown)}（可用 fps/robot_type/state/action/cameras）"
        )

    if "state" not in raw:
        raise ValueError(f"{config_path}: 缺少 state")
    if "cameras" not in raw:
        raise ValueError(f"{config_path}: 缺少 cameras")

    state = _parse_vector(raw["state"], f"{config_path}: state")
    action = (
        _parse_vector(raw["action"], f"{config_path}: action")
        if raw.get("action") is not None
        else state
    )

    camera_seen: set[str] = set()
    cameras = tuple(
        _parse_camera(entry, f"{config_path}: cameras[{i}]", camera_seen)
        for i, entry in enumerate(raw["cameras"] or [])
    )

    fps = raw.get("fps", 15)
    if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
        raise ValueError(f"{config_path}: fps 必须是正整数，收到 {fps!r}")

    robot_type = raw.get("robot_type", "galaxea_r1pro")
    if not isinstance(robot_type, str) or not robot_type:
        raise ValueError(f"{config_path}: robot_type 必须是非空字符串")

    return ConversionConfig(
        state=state,
        action=action,
        cameras=cameras,
        fps=fps,
        robot_type=robot_type,
        path=str(config_path),
    )


def parse_images(value: str) -> list[str]:
    """旧版 --images 参数：all / both / 单路相机 / none。"""
    if value == "none":
        return []
    if value == "both":
        return ["wrist_left", "wrist_right"]
    if value == "all":
        return ["wrist_left", "wrist_right", "head_left", "head_right"]
    if value not in IMAGE_TOPICS:
        raise ValueError(f"未知相机 {value!r}，可用：all / both / none / {', '.join(IMAGE_TOPICS)}")
    return [value]


def config_from_flags(args, allow_g05: bool = True) -> ConversionConfig:
    """把旧的 --images / --g05 / --no-torso 参数翻译成配置（向后兼容）。"""
    g05 = allow_g05 and bool(getattr(args, "g05", False))
    # 旧的 --g05 语义：强制 16 维（无躯干）
    include_torso = bool(getattr(args, "include_torso", True)) and not g05

    sources = ["arm_left", "gripper_left", "arm_right", "gripper_right"]
    if include_torso:
        sources.append("torso")

    image_sources = parse_images(getattr(args, "images", "all"))
    if g05:
        image_sources = [key for key in G05_CAMERA_ORDER if key in image_sources]
        if not image_sources:
            raise ValueError("--g05 需要至少一路相机：head_left / wrist_left / wrist_right")
        cameras = tuple(
            CameraSpec(source=key, name=G05_CAMERA_NAMES[key]) for key in image_sources
        )
    else:
        cameras = tuple(CameraSpec(source=key, name=key) for key in image_sources)

    state = _parse_vector(list(sources), "legacy state")
    fps = getattr(args, "fps", None) or 15
    return ConversionConfig(state=state, action=state, cameras=cameras, fps=fps)


def has_legacy_flags(argv: list[str] | None = None) -> bool:
    """命令行里是否显式出现了旧参数。"""
    args = sys.argv[1:] if argv is None else argv
    for arg in args:
        for flag in LEGACY_FLAGS:
            if arg == flag or arg.startswith(f"{flag}="):
                return True
    return False


def resolve_layout(
    args,
    *,
    allow_g05: bool = True,
    argv: list[str] | None = None,
) -> ConversionConfig:
    """选择本次转换的布局。

    优先级：--config > 显式旧参数 > 默认 configs/g05.yaml。
    """
    if getattr(args, "config", None):
        return load_config(args.config)
    if DEFAULT_CONFIG.is_file() and not has_legacy_flags(argv):
        return load_config(DEFAULT_CONFIG)
    return config_from_flags(args, allow_g05=allow_g05)
