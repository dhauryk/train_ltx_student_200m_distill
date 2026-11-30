from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel

from .checkpoint import CheckpointManager, TrainingCursor
from .config import TrainConfig
from .packs import file_sha256, iter_pack_records
from .state import StateDB


def stateless_seed(*values: object) -> int:
    text = ":".join(str(value) for value in values)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    return latents.permute(0, 2, 3, 4, 1).flatten(1, 3)


def unpack_latents(
    tokens: torch.Tensor,
    frames: int,
    height: int,
    width: int,
) -> torch.Tensor:
    return tokens.reshape(tokens.shape[0], frames, height, width, -1).permute(
        0, 4, 1, 2, 3
    )


def shifted_sigma(generator: torch.Generator, mu: float, device: torch.device) -> torch.Tensor:
    normal = torch.randn((), generator=generator, device=device)
    sigma = torch.sigmoid(normal)
    shift = math.exp(mu)
    return shift / (shift + (1.0 / sigma - 1.0))


def calculate_shift(
    sequence_length: int,
    base_sequence_length: int,
    max_sequence_length: int,
    base_shift: float,
    max_shift: float,
) -> float:
    slope = (max_shift - base_shift) / (
        max_sequence_length - base_sequence_length
    )
    intercept = base_shift - slope * base_sequence_length
    return sequence_length * slope + intercept


class DistillationTrainer:
    def __init__(
        self,
        config: TrainConfig,
        pipe: LTXImageToVideoPipeline,
        student: LTXVideoTransformer3DModel,
        state: StateDB,
    ):
        self.config = config
        self.pipe = pipe
        self.state = state
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.teacher = pipe.transformer.to(self.device, self.dtype).eval()
        self.teacher.requires_grad_(False)
        self.student = student.to(self.device, torch.float32).train()
        self.student.enable_gradient_checkpointing()
        self.pipe.vae.requires_grad_(False)
        self.pipe.vae.eval()
        self.pipe.text_encoder.to("cpu")
        self.pipe.vae.to("cpu")
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=config.training.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=config.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            self._lr_multiplier,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.checkpoints = CheckpointManager(
            config.project.workspace / "checkpoints",
            config.digest(),
        )
        loaded = self.checkpoints.load(
            self.student,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.device,
        )
        if (
            loaded is None
            and int(state.get_metadata("committed_step", 0)) > 0
        ):
            raise RuntimeError("No valid checkpoint remains for this non-empty run")
        self.cursor = loaded.cursor if loaded else TrainingCursor()
        if loaded is None:
            self.state.reconcile_checkpoint(0, [], None)
        else:
            dataset_state = loaded.payload["dataset_state"]
            for source in ("openvid", "finevideo"):
                expected = dataset_state[f"{source}_revision"]
                actual = self.state.get_metadata(f"{source}_revision")
                if expected != actual:
                    raise RuntimeError(f"{source} dataset revision changed")
            self.state.reconcile_checkpoint(
                self.cursor.update,
                dataset_state.get("consumed_pack_ids", []),
                self.cursor.pack_id,
            )
        self.empty_prompt = torch.load(
            config.project.workspace / "empty_prompt.pt",
            map_location="cpu",
            weights_only=False,
        )
        self.validation_records = torch.load(
            config.project.workspace / "validation.pt",
            map_location="cpu",
            weights_only=False,
        )["records"]
        self.best_validation = float(
            state.get_metadata("best_validation", float("inf"))
        )
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        self.lpips.requires_grad_(False)
        scheduler_config = self.pipe.scheduler.config
        self.scheduler_config = {
            "base_sequence_length": int(
                scheduler_config.get("base_image_seq_len", 256)
            ),
            "max_sequence_length": int(
                scheduler_config.get("max_image_seq_len", 4096)
            ),
            "base_shift": float(scheduler_config.get("base_shift", 0.5)),
            "max_shift": float(scheduler_config.get("max_shift", 1.15)),
        }

    def close(self) -> None:
        self.state.close()
        del self.optimizer
        del self.scheduler
        del self.teacher
        del self.student
        del self.pipe
        gc.collect()
        torch.cuda.empty_cache()

    def _lr_multiplier(self, update: int) -> float:
        training = self.config.training
        if update < training.warmup_updates:
            return (update + 1) / max(1, training.warmup_updates)
        progress = (update - training.warmup_updates) / max(
            1,
            training.max_updates - training.warmup_updates,
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return training.min_learning_rate_ratio + (
            1.0 - training.min_learning_rate_ratio
        ) * cosine

    def _task_weight(self) -> float:
        if self.cursor.update < self.config.training.repair_updates:
            return self.config.training.task_loss_weight_repair
        return self.config.training.task_loss_weight_main

    def _prompt(
        self,
        record: dict,
        validation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        drop = (
            not validation
            and
            stateless_seed(
                self.config.project.seed,
                record["sample_id"],
                self.cursor.update,
                "caption",
            )
            / float(2**64)
            < self.config.training.caption_dropout
        )
        source = self.empty_prompt if drop else record
        embeds = source["prompt_embeds"].unsqueeze(0).to(
            self.device,
            self.dtype,
        )
        mask = source["prompt_mask"].unsqueeze(0).to(self.device)
        return embeds, mask

    def _conditioning_mask(
        self,
        record: dict,
        latent_shape: torch.Size,
    ) -> torch.Tensor:
        mask = torch.ones(
            1,
            latent_shape[2],
            latent_shape[3],
            latent_shape[4],
            device=self.device,
            dtype=torch.float32,
        )
        if record["mode"] == "i2v":
            mask[:, 0] = 0.0
        return mask.flatten(1)

    def _forward(
        self,
        model: LTXVideoTransformer3DModel,
        tokens: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_mask: torch.Tensor,
        latent_shape: torch.Size,
        fps: int,
    ) -> torch.Tensor:
        return model(
            hidden_states=tokens,
            encoder_hidden_states=prompt_embeds,
            timestep=timesteps,
            encoder_attention_mask=prompt_mask,
            num_frames=latent_shape[2],
            height=latent_shape[3],
            width=latent_shape[4],
            rope_interpolation_scale=(
                self.pipe.vae_temporal_compression_ratio / fps,
                self.pipe.vae_spatial_compression_ratio,
                self.pipe.vae_spatial_compression_ratio,
            ),
            return_dict=False,
        )[0].float()

    def compute_loss(
        self,
        record: dict,
        validation: bool = False,
    ) -> dict[str, torch.Tensor]:
        clean = record["latents"].unsqueeze(0).to(
            self.device,
            torch.float32,
        )
        prompt_embeds, prompt_mask = self._prompt(record, validation)
        generated_mask = self._conditioning_mask(record, clean.shape)
        generator = torch.Generator(device=self.device).manual_seed(
            stateless_seed(
                self.config.project.seed,
                record["sample_id"],
                0 if validation else self.cursor.update,
                "noise",
            )
        )
        sequence_length = clean.shape[2] * clean.shape[3] * clean.shape[4]
        mu = calculate_shift(sequence_length, **self.scheduler_config)
        sigma = shifted_sigma(generator, mu, self.device)
        noise = torch.randn(
            clean.shape,
            generator=generator,
            device=self.device,
            dtype=clean.dtype,
        )
        noisy = (1.0 - sigma) * clean + sigma * noise
        if record["mode"] == "i2v":
            noisy[:, :, :1] = clean[:, :, :1]
        tokens = pack_latents(noisy)
        token_timesteps = sigma.mul(1000.0).expand(1, tokens.shape[1])
        token_timesteps = token_timesteps * generated_mask
        flow_target = pack_latents(noise - clean)

        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            teacher_prediction = self._forward(
                self.teacher,
                tokens,
                token_timesteps,
                prompt_embeds,
                prompt_mask,
                clean.shape,
                self.config.data.target_fps,
            )
        with torch.autocast("cuda", dtype=self.dtype):
            student_prediction = self._forward(
                self.student,
                tokens,
                token_timesteps,
                prompt_embeds,
                prompt_mask,
                clean.shape,
                self.config.data.target_fps,
            )

        mask = generated_mask.unsqueeze(-1)
        denominator = mask.sum().clamp_min(1.0) * student_prediction.shape[-1]
        kd = ((student_prediction - teacher_prediction).square() * mask).sum()
        kd = kd / denominator
        task = ((student_prediction - flow_target).square() * mask).sum()
        task = task / denominator
        task_weight = self._task_weight()
        total = (1.0 - task_weight) * kd + task_weight * task
        return {"loss": total, "kd": kd, "task": task, "sigma": sigma}

    def _padded_prompts(
        self,
        record: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        positive = record["prompt_embeds"].to(self.device, self.dtype)
        positive_mask = record["prompt_mask"].to(self.device)
        negative = self.empty_prompt["prompt_embeds"].to(self.device, self.dtype)
        negative_mask = self.empty_prompt["prompt_mask"].to(self.device)
        length = max(positive.shape[0], negative.shape[0])

        def pad(value: torch.Tensor, target: int) -> torch.Tensor:
            return F.pad(value, (0, 0, 0, target - value.shape[0]))

        def pad_mask(value: torch.Tensor, target: int) -> torch.Tensor:
            return F.pad(value, (0, target - value.shape[0]))

        return (
            pad(positive, length).unsqueeze(0),
            pad_mask(positive_mask, length).unsqueeze(0),
            pad(negative, length).unsqueeze(0),
            pad_mask(negative_mask, length).unsqueeze(0),
        )

    @torch.no_grad()
    def _cfg_prediction(
        self,
        model: LTXVideoTransformer3DModel,
        tokens: torch.Tensor,
        token_timesteps: torch.Tensor,
        record: dict,
        latent_shape: torch.Size,
    ) -> torch.Tensor:
        positive, positive_mask, negative, negative_mask = self._padded_prompts(
            record
        )
        prediction = self._forward(
            model,
            torch.cat([tokens, tokens]),
            torch.cat([token_timesteps, token_timesteps]),
            torch.cat([negative, positive]),
            torch.cat([negative_mask, positive_mask]),
            torch.Size((2, *latent_shape[1:])),
            self.config.data.target_fps,
        )
        unconditional, conditional = prediction.chunk(2)
        scale = self.config.validation.guidance_scale
        return unconditional + scale * (conditional - unconditional)

    @torch.no_grad()
    def _endpoint(
        self,
        model: LTXVideoTransformer3DModel,
        record: dict,
        initial: torch.Tensor,
    ) -> torch.Tensor:
        scheduler = copy.deepcopy(self.pipe.scheduler)
        latent_shape = initial.shape
        sequence_length = latent_shape[2] * latent_shape[3] * latent_shape[4]
        mu = calculate_shift(sequence_length, **self.scheduler_config)
        sigmas = np.linspace(
            1.0,
            1.0 / self.config.validation.inference_steps,
            self.config.validation.inference_steps,
        )
        scheduler.set_timesteps(
            sigmas=sigmas,
            device=self.device,
            mu=mu,
        )
        state = initial.clone()
        clean = record["latents"].unsqueeze(0).to(self.device, torch.float32)
        if record["mode"] == "i2v":
            state[:, :, :1] = clean[:, :, :1]
        generated_mask = self._conditioning_mask(record, state.shape)
        packed = pack_latents(state)
        for index, timestep in enumerate(scheduler.timesteps):
            token_timesteps = timestep.expand(1, packed.shape[1]) * generated_mask
            with torch.autocast("cuda", dtype=self.dtype):
                prediction = self._cfg_prediction(
                    model,
                    packed,
                    token_timesteps,
                    record,
                    state.shape,
                )
            delta = (
                scheduler.sigmas[index + 1] - scheduler.sigmas[index]
            ).to(self.device, torch.float32)
            packed = packed + delta * prediction * generated_mask.unsqueeze(-1)
        return unpack_latents(
            packed,
            latent_shape[2],
            latent_shape[3],
            latent_shape[4],
        )

    @torch.no_grad()
    def _decode_frames(self, latents: torch.Tensor) -> torch.Tensor:
        vae = self.pipe.vae.to(self.device, self.dtype)
        mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(
            latents.device,
            latents.dtype,
        )
        std = vae.latents_std.view(1, -1, 1, 1, 1).to(
            latents.device,
            latents.dtype,
        )
        value = latents * std / vae.config.scaling_factor + mean
        timestep = None
        if vae.config.timestep_conditioning:
            timestep = torch.zeros(
                value.shape[0],
                device=self.device,
                dtype=self.dtype,
            )
        video = vae.decode(
            value.to(self.dtype),
            timestep,
            return_dict=False,
        )[0]
        indices = [video.shape[2] // 2, video.shape[2] - 1]
        frames = video[:, :, indices].permute(0, 2, 1, 3, 4)
        frames = frames.reshape(-1, 3, frames.shape[-2], frames.shape[-1])
        return F.interpolate(
            frames.float(),
            size=(256, 256),
            mode="bilinear",
            align_corners=False,
        ).clamp(-1.0, 1.0)

    @torch.no_grad()
    def endpoint_metrics(self, record: dict) -> dict[str, float]:
        clean = record["latents"].unsqueeze(0)
        generator = torch.Generator(device=self.device).manual_seed(
            stateless_seed(
                self.config.project.seed,
                record["sample_id"],
                "validation-endpoint",
            )
        )
        initial = torch.randn(
            clean.shape,
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        teacher_endpoint = self._endpoint(self.teacher, record, initial)
        student_endpoint = self._endpoint(self.student, record, initial)
        endpoint_mse = F.mse_loss(student_endpoint, teacher_endpoint)
        student_frames = self._decode_frames(student_endpoint)
        teacher_frames = self._decode_frames(teacher_endpoint)
        perceptual = self.lpips(student_frames, teacher_frames).mean()
        self.pipe.vae.to("cpu")
        torch.cuda.empty_cache()
        return {
            "endpoint_mse": float(endpoint_mse.cpu()),
            "endpoint_lpips": float(perceptual.cpu()),
        }

    def _optimizer_step(self, divisor: int) -> None:
        for parameter in self.student.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(divisor)
        torch.nn.utils.clip_grad_norm_(
            self.student.parameters(),
            self.config.training.max_grad_norm,
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.cursor.update += 1
        self.cursor.microbatch = 0
        self.cursor.phase = (
            "repair"
            if self.cursor.update < self.config.training.repair_updates
            else "main"
        )

    def _checkpoint(self) -> Path:
        dataset_state = {
            "openvid_revision": self.state.get_metadata("openvid_revision"),
            "finevideo_revision": self.state.get_metadata("finevideo_revision"),
            "consumed_pack_ids": [
                row["pack_id"]
                for row in self.state.packs_with_status(
                    "consumed_pending_checkpoint"
                )
            ],
        }
        path = self.checkpoints.save(
            self.student,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.cursor,
            dataset_state,
        )
        self.state.mark_checkpoint_committed(self.cursor.update)
        protected_packs = self.checkpoints.referenced_pack_ids()
        oldest_step = self.checkpoints.oldest_retained_step()
        for pack in self.state.reclaimable_packs():
            if pack["pack_id"] in protected_packs:
                continue
            if (
                pack["consumed_step"] is None
                or pack["consumed_step"] > oldest_step
            ):
                continue
            Path(pack["path"]).unlink(missing_ok=True)
            self.state.set_pack_status(pack["pack_id"], "deleted")
        return path

    def _save_best(self, metrics: dict[str, float]) -> None:
        if metrics["validation_loss"] >= self.best_validation:
            return
        self.best_validation = metrics["validation_loss"]
        self.state.set_metadata("best_validation", self.best_validation)
        target = self.config.project.workspace / "best"
        temporary = target.with_name("best.tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        self.student.save_pretrained(temporary, safe_serialization=True)
        (temporary / "metrics.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )
        (temporary / "COMMITTED").write_text(
            json.dumps({"config_digest": self.config.digest()}),
            encoding="utf-8",
        )
        shutil.rmtree(target, ignore_errors=True)
        temporary.replace(target)

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        was_training = self.student.training
        self.student.eval()
        totals = {"kd": 0.0, "task": 0.0}
        records = self.validation_records
        for record in records:
            losses = self.compute_loss(record, validation=True)
            totals["kd"] += float(losses["kd"].cpu())
            totals["task"] += float(losses["task"].cpu())
        count = max(1, len(records))
        metrics = {
            "kd": totals["kd"] / count,
            "task": totals["task"] / count,
        }
        endpoint_totals = {"endpoint_mse": 0.0, "endpoint_lpips": 0.0}
        endpoint_count = min(2, len(records))
        for record in records[:endpoint_count]:
            values = self.endpoint_metrics(record)
            for name in endpoint_totals:
                endpoint_totals[name] += values[name]
        for name, value in endpoint_totals.items():
            metrics[name] = value / max(1, endpoint_count)
        metrics["validation_loss"] = (
            metrics["kd"]
            + 0.25 * metrics["task"]
            + 0.25 * metrics["endpoint_mse"]
            + 0.20 * metrics["endpoint_lpips"]
        )
        self.student.train(was_training)
        self._save_best(metrics)
        return metrics

    def train_pack(self, pack_row: object) -> bool:
        pack_id = pack_row["pack_id"]
        path = Path(pack_row["path"])
        start = self.cursor.record_offset if self.cursor.pack_id == pack_id else 0
        self.cursor.pack_id = pack_id
        self.state.set_pack_status(pack_id, "leased")
        accumulated = 0
        running = {"loss": 0.0, "kd": 0.0, "task": 0.0}
        running_count = 0

        for index, record in iter_pack_records(path, start):
            self.cursor.record_offset = index + 1
            if record["split"] == "validation":
                continue
            losses = self.compute_loss(record)
            losses["loss"].backward()
            accumulated += 1
            self.cursor.microbatch = accumulated
            for name in running:
                running[name] += float(losses[name].detach().cpu())
            running_count += 1

            if accumulated == self.config.training.gradient_accumulation:
                self._optimizer_step(accumulated)
                accumulated = 0
                if self.cursor.update % self.config.training.log_every == 0:
                    print(
                        f"step={self.cursor.update} "
                        f"loss={running['loss'] / running_count:.6f} "
                        f"kd={running['kd'] / running_count:.6f} "
                        f"task={running['task'] / running_count:.6f}"
                    )
                    running = {"loss": 0.0, "kd": 0.0, "task": 0.0}
                    running_count = 0
                if self.cursor.update % self.config.training.checkpoint_every == 0:
                    self._checkpoint()
                if (
                    self.cursor.update % self.config.training.validate_every == 0
                ):
                    print("validation:", self.validate())
                if self.cursor.update >= self.config.training.max_updates:
                    break

        if accumulated:
            self._optimizer_step(accumulated)
        self.state.set_pack_status(
            pack_id,
            "consumed_pending_checkpoint",
            self.cursor.update,
        )
        self.cursor.pack_id = None
        self.cursor.record_offset = 0
        self._checkpoint()
        print("validation:", self.validate())
        return self.cursor.update >= self.config.training.max_updates
