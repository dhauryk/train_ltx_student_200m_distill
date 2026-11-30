from __future__ import annotations

import gc
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from diffusers import LTXImageToVideoPipeline

from .config import Bucket, TrainConfig
from .sources import SourceShard, download_next_shard, ensure_disk_budget
from .state import StateDB
from .video import decode_clip, image_view, iter_source_items


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_integer(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def tensor_bytes(value: torch.Tensor) -> int:
    return value.numel() * value.element_size()


@dataclass
class DerivedRecord:
    sample_id: str
    source: str
    caption: str
    split: str
    mode: str
    height: int
    width: int
    frames: int
    latents: torch.Tensor
    prompt_embeds: torch.Tensor
    prompt_mask: torch.Tensor
    attribution: dict[str, str]

    def size_bytes(self) -> int:
        return (
            tensor_bytes(self.latents)
            + tensor_bytes(self.prompt_embeds)
            + tensor_bytes(self.prompt_mask)
        )

    def serialize(self) -> dict:
        return self.__dict__


class PackWriter:
    def __init__(
        self,
        config: TrainConfig,
        state: StateDB,
        shard: SourceShard,
    ):
        self.config = config
        self.state = state
        self.shard = shard
        self.records: list[dict] = []
        self.bytes = 0
        self.index = 0
        self.staged: list[dict] = []
        self.target_bytes = config.data.pack_target_mb * 1024**2
        self.pack_dir = config.project.workspace / "packs"
        self.pack_dir.mkdir(parents=True, exist_ok=True)

    def add(self, record: DerivedRecord) -> None:
        self.records.append(record.serialize())
        self.bytes += record.size_bytes()
        if self.bytes >= self.target_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return
        pack_id = f"{self.shard.source}-{self.shard.shard_id}-{self.index:04d}"
        path = self.pack_dir / f"{pack_id}.pt"
        partial = path.with_suffix(".pt.partial")
        path.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
        payload = {
            "version": 1,
            "source": self.shard.source,
            "shard_id": self.shard.shard_id,
            "records": self.records,
        }
        torch.save(payload, partial)
        with partial.open("rb+") as handle:
            os.fsync(handle.fileno())
        digest = file_sha256(partial)
        partial.replace(path)
        self.staged.append(
            {
                "pack_id": pack_id,
                "path": path,
                "sha256": digest,
                "records": len(self.records),
                "bytes": path.stat().st_size,
            }
        )
        self.records = []
        self.bytes = 0
        self.index += 1

    def commit(self, accepted_records: int) -> None:
        self.flush()
        self.state.commit_shard_packs(
            self.shard.source,
            self.shard.shard_id,
            self.staged,
            accepted_records,
        )


class LatentEncoder:
    def __init__(
        self,
        pipe: LTXImageToVideoPipeline,
        config: TrainConfig,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.pipe = pipe
        self.config = config
        self.device = device
        self.dtype = dtype

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        value = video.permute(1, 0, 2, 3).unsqueeze(0).to(
            self.device,
            self.dtype,
        )
        distribution = self.pipe.vae.encode(value).latent_dist
        latents = distribution.mode()
        mean = self.pipe.vae.latents_mean.view(1, -1, 1, 1, 1).to(
            latents.device,
            latents.dtype,
        )
        std = self.pipe.vae.latents_std.view(1, -1, 1, 1, 1).to(
            latents.device,
            latents.dtype,
        )
        latents = (
            (latents - mean)
            * self.pipe.vae.config.scaling_factor
            / std
        )
        return latents[0].to("cpu", torch.bfloat16)

    @torch.no_grad()
    def encode_caption(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        embeds, mask, _, _ = self.pipe.encode_prompt(
            prompt=[caption],
            do_classifier_free_guidance=False,
            num_videos_per_prompt=1,
            max_sequence_length=self.config.data.max_caption_tokens,
            device=self.device,
            dtype=self.dtype,
        )
        length = max(1, int(mask[0].sum().item()))
        return (
            embeds[0, :length].to("cpu", torch.bfloat16),
            mask[0, :length].to("cpu", torch.bool),
        )

    def save_empty_prompt(self) -> None:
        path = self.config.project.workspace / "empty_prompt.pt"
        if path.exists():
            try:
                torch.load(path, map_location="cpu", weights_only=False)
                return
            except Exception:
                path.unlink()
        embeds, mask = self.encode_caption("")
        partial = path.with_suffix(".pt.partial")
        torch.save({"prompt_embeds": embeds, "prompt_mask": mask}, partial)
        with partial.open("rb+") as handle:
            os.fsync(handle.fileno())
        partial.replace(path)


def choose_bucket(
    config: TrainConfig,
    sample_id: str,
    available_seconds: float | None = None,
) -> Bucket:
    buckets = config.data.buckets
    if available_seconds is not None:
        buckets = tuple(
            bucket
            for bucket in buckets
            if (bucket.frames - 1) / config.data.target_fps
            <= available_seconds
        )
        if not buckets:
            raise ValueError("Scene is shorter than every configured bucket")
    return buckets[stable_integer(sample_id + ":bucket") % len(buckets)]


def choose_mode(config: TrainConfig, sample_id: str) -> str:
    unit = stable_integer(sample_id + ":mode") / float(2**64)
    if unit < config.data.image_view_weight:
        return "image"
    video_unit = (
        unit - config.data.image_view_weight
    ) / max(1e-8, 1.0 - config.data.image_view_weight)
    return "t2v" if video_unit < config.data.t2v_probability else "i2v"


def encode_source_shard(
    config: TrainConfig,
    state: StateDB,
    pipe: LTXImageToVideoPipeline,
    device: torch.device,
    dtype: torch.dtype,
) -> int:
    ensure_disk_budget(config)
    shard, raw_path = download_next_shard(config, state)
    state.set_shard_status(shard.source, shard.shard_id, "encoding", raw_path)
    writer = PackWriter(config, state, shard)
    encoder = LatentEncoder(pipe, config, device, dtype)
    encoder.save_empty_prompt()
    temp_dir = config.project.workspace / "raw" / "samples"
    accepted = 0
    rejection_path = (
        config.project.workspace / "logs" / "rejections.jsonl"
    )
    rejection_path.parent.mkdir(parents=True, exist_ok=True)

    for item in iter_source_items(shard, raw_path, temp_dir):
        try:
            available_seconds = (
                None
                if item.start_seconds is None or item.end_seconds is None
                else item.end_seconds - item.start_seconds
            )
            bucket = choose_bucket(
                config,
                item.sample_id,
                available_seconds,
            )
            mode = choose_mode(config, item.sample_id)
            video = decode_clip(
                item.video_path,
                bucket,
                config.data.target_fps,
                item.sample_id,
                item.start_seconds,
                item.end_seconds,
            )
            if mode == "image":
                video = image_view(video)
            latents = encoder.encode_video(video)
            prompt_embeds, prompt_mask = encoder.encode_caption(item.caption)
            split = "validation" if stable_integer(item.sample_id) % 100 == 0 else "train"
            writer.add(
                DerivedRecord(
                    sample_id=item.sample_id,
                    source=item.source,
                    caption=item.caption,
                    split=split,
                    mode=mode,
                    height=bucket.height,
                    width=bucket.width,
                    frames=video.shape[0],
                    latents=latents,
                    prompt_embeds=prompt_embeds,
                    prompt_mask=prompt_mask,
                    attribution=item.attribution,
                )
            )
            accepted += 1
        except Exception as error:
            with rejection_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "sample_id": item.sample_id,
                            "error": str(error),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    writer.commit(accepted)
    raw_path.unlink(missing_ok=True)
    state.set_shard_status(shard.source, shard.shard_id, "deleted")
    gc.collect()
    torch.cuda.empty_cache()
    return accepted


def load_pack(path: Path) -> list[dict]:
    return torch.load(path, map_location="cpu", weights_only=False)["records"]


def iter_pack_records(path: Path, start: int = 0) -> Iterator[tuple[int, dict]]:
    records = load_pack(path)
    for index in range(start, len(records)):
        yield index, records[index]


def ready_pack_bytes(state: StateDB) -> int:
    return sum(row["bytes"] for row in state.ready_packs())


def ensure_validation_pack(
    config: TrainConfig,
    state: StateDB,
) -> list[dict]:
    path = config.project.workspace / "validation.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)["records"]
    records: list[dict] = []
    for pack in state.ready_packs():
        for _, record in iter_pack_records(Path(pack["path"])):
            if record["split"] == "validation":
                records.append(record)
                if len(records) >= config.validation.samples:
                    break
        if len(records) >= config.validation.samples:
            break
    if len(records) < config.validation.samples:
        return []
    partial = path.with_suffix(".pt.partial")
    torch.save({"records": records}, partial)
    with partial.open("rb+") as handle:
        os.fsync(handle.fileno())
    partial.replace(path)
    return records
