from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path
from typing import Iterator

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .config import Bucket
from .sources import SourceShard
from .types import SourceItem


def _stable_unit_interval(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _caption(metadata: object) -> str:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return metadata
    if isinstance(metadata, dict):
        for key in (
            "caption",
            "text",
            "description",
            "scene_description",
            "title",
        ):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for value in metadata.values():
            result = _caption(value)
            if result:
                return result
    if isinstance(metadata, list):
        for value in metadata:
            result = _caption(value)
            if result:
                return result
    return ""


def _finevideo_caption(metadata: object) -> str:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return metadata
    if not isinstance(metadata, dict):
        return ""
    content = metadata.get("content_metadata", {})
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            content = {}
    if isinstance(content, dict):
        for key in ("description", "summary", "title"):
            value = content.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for key in ("description", "summary", "title"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _seconds(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _finevideo_scenes(metadata: object, sample_id: str) -> list[dict]:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return []
    if not isinstance(metadata, dict):
        return []
    content = metadata.get("content_metadata", {})
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return []
    scenes = content.get("scenes", []) if isinstance(content, dict) else []
    if not scenes:
        return []
    offset = int(_stable_unit_interval(sample_id + ":scene") * len(scenes))
    return [scenes[(offset + index) % len(scenes)] for index in range(min(2, len(scenes)))]


def iter_openvid_items(
    shard: SourceShard,
    path: Path,
    temp_dir: Path,
) -> Iterator[SourceItem]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r") as archive:
        members = {
            (Path(member.name).stem, Path(member.name).suffix): member
            for member in archive.getmembers()
        }
        keys = sorted(
            key
            for key, suffix in members
            if suffix == ".mp4"
        )
        for key in keys:
            video_member = members[(key, ".mp4")]
            json_member = members.get((key, ".json"))
            video_path = temp_dir / f"{shard.shard_id}-{key}.mp4"
            with archive.extractfile(video_member) as source, video_path.open("wb") as target:
                target.write(source.read())
            metadata = {}
            if json_member is not None:
                with archive.extractfile(json_member) as handle:
                    metadata = json.loads(handle.read())
            try:
                yield SourceItem(
                    source="openvid",
                    shard_id=shard.shard_id,
                    sample_id=f"openvid:{shard.shard_id}:{key}",
                    caption=_caption(metadata)
                    or "A natural video scene with coherent motion.",
                    video_path=video_path,
                    attribution={"upstream": str(metadata.get("source", "OpenVid-1M"))},
                )
            finally:
                video_path.unlink(missing_ok=True)


def iter_finevideo_items(
    shard: SourceShard,
    path: Path,
    temp_dir: Path,
) -> Iterator[SourceItem]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(path)
    columns = [
        name
        for name in ("mp4", "json")
        if name in parquet.schema_arrow.names
    ]
    row_index = 0
    for batch in parquet.iter_batches(batch_size=1, columns=columns):
        row = batch.to_pylist()[0]
        video_bytes = row["mp4"]
        metadata = row.get("json", {})
        video_path = temp_dir / f"{shard.shard_id}-{row_index:05d}.mp4"
        video_path.write_bytes(video_bytes)
        sample_id = f"finevideo:{shard.shard_id}:{row_index}"
        row_index += 1
        try:
            scenes = _finevideo_scenes(metadata, sample_id)
            if not scenes:
                scenes = [None]
            for scene_index, scene in enumerate(scenes):
                caption = _finevideo_caption(metadata)
                start_seconds = None
                end_seconds = None
                if scene is not None:
                    activities = scene.get("activities", [])
                    descriptions = [
                        activity["description"].strip()
                        for activity in activities
                        if isinstance(activity, dict)
                        and isinstance(activity.get("description"), str)
                    ]
                    caption = " ".join(descriptions) or scene.get("title", caption)
                    timestamps = scene.get("timestamps", {})
                    start_seconds = _seconds(timestamps["start_timestamp"])
                    end_seconds = _seconds(timestamps["end_timestamp"])
                yield SourceItem(
                    source="finevideo",
                    shard_id=shard.shard_id,
                    sample_id=f"{sample_id}:scene:{scene_index}",
                    caption=caption
                    or "A natural video scene with coherent motion.",
                    video_path=video_path,
                    attribution={"upstream": "FineVideo / YouTube Commons CC-BY"},
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                )
        finally:
            video_path.unlink(missing_ok=True)


def iter_source_items(
    shard: SourceShard,
    path: Path,
    temp_dir: Path,
) -> Iterator[SourceItem]:
    if shard.source == "openvid":
        yield from iter_openvid_items(shard, path, temp_dir)
    else:
        yield from iter_finevideo_items(shard, path, temp_dir)


def _center_crop(frame: Image.Image, width: int, height: int) -> Image.Image:
    source_ratio = frame.width / frame.height
    target_ratio = width / height
    if source_ratio > target_ratio:
        crop_width = round(frame.height * target_ratio)
        left = (frame.width - crop_width) // 2
        frame = frame.crop((left, 0, left + crop_width, frame.height))
    else:
        crop_height = round(frame.width / target_ratio)
        top = (frame.height - crop_height) // 2
        frame = frame.crop((0, top, frame.width, top + crop_height))
    return frame.resize((width, height), Image.Resampling.LANCZOS)


def decode_clip(
    path: Path,
    bucket: Bucket,
    target_fps: int,
    sample_id: str,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
) -> torch.Tensor:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        source_fps = float(stream.average_rate or target_fps)
        duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
        clip_duration = (bucket.frames - 1) / target_fps
        range_start = 0.0 if start_seconds is None else start_seconds
        range_end = duration if end_seconds is None else min(duration, end_seconds)
        max_start = max(
            range_start,
            range_end - clip_duration - 1.0 / source_fps,
        )
        start = range_start + _stable_unit_interval(sample_id) * (
            max_start - range_start
        )
        if start > 0:
            container.seek(
                int(start / float(stream.time_base)),
                stream=stream,
                backward=True,
            )
        decoded: list[tuple[float, Image.Image]] = []
        stop = start + clip_duration + 2.0 / source_fps
        for frame in container.decode(stream):
            timestamp = float(frame.pts * stream.time_base) if frame.pts is not None else 0.0
            if timestamp + 1.0 / source_fps < start:
                continue
            decoded.append((timestamp, frame.to_image()))
            if timestamp >= stop:
                break
    if len(decoded) < 2:
        raise ValueError(f"Not enough frames in {path}")
    times = np.asarray([timestamp for timestamp, _ in decoded])
    targets = start + np.arange(bucket.frames) / target_fps
    indices = np.abs(times[:, None] - targets[None, :]).argmin(axis=0)
    frames = [
        np.asarray(
            _center_crop(decoded[index][1], bucket.width, bucket.height),
            dtype=np.uint8,
        )
        for index in indices
    ]
    tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
    return tensor.div(127.5).sub(1.0)


def image_view(video: torch.Tensor) -> torch.Tensor:
    middle = video.shape[0] // 2
    return video[middle : middle + 1]
