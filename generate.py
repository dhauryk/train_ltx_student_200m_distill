from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel
from diffusers.utils import export_to_video
from PIL import Image

from ltx09b.checkpoint import CheckpointManager
from ltx09b.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a two-second image-to-video sample with the 0.9B student."
    )
    parser.add_argument("--config", default="config/train.yaml")
    parser.add_argument("--image", default=None)
    parser.add_argument("--output", default="outputs/girl_2s.mp4")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    return parser.parse_args()


def student_path(
    workspace: Path,
    initialization_path: Path,
    config_digest: str,
) -> Path:
    best = workspace / "best"
    best_commit = best / "COMMITTED"
    if best_commit.exists():
        metadata = json.loads(best_commit.read_text(encoding="utf-8"))
        if metadata["config_digest"] == config_digest:
            return best
    latest = CheckpointManager(
        workspace / "checkpoints",
        config_digest,
    ).latest()
    if latest is not None:
        return latest / "student"
    return initialization_path


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    generation = config.generation
    image_path = Path(args.image).resolve() if args.image else generation.image
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    student = LTXVideoTransformer3DModel.from_pretrained(
        student_path(
            config.project.workspace,
            config.student.initialization_path,
            config.digest(),
        ),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe = LTXImageToVideoPipeline.from_pretrained(
        config.teacher.model_id,
        revision=config.teacher.revision,
        transformer=student,
        torch_dtype=torch.bfloat16,
        cache_dir=config.project.workspace / "cache",
    ).to("cuda")
    pipe.vae.enable_tiling()
    image = Image.open(image_path).convert("RGB")
    prompt = args.prompt or generation.prompt
    negative_prompt = args.negative_prompt or generation.negative_prompt
    seed = generation.seed if args.seed is None else args.seed
    guidance = (
        generation.guidance_scale
        if args.guidance_scale is None
        else args.guidance_scale
    )
    steps = generation.inference_steps if args.steps is None else args.steps

    with torch.inference_mode():
        frames = pipe(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=generation.width,
            height=generation.height,
            num_frames=generation.frames,
            frame_rate=generation.fps,
            num_inference_steps=steps,
            guidance_scale=guidance,
            decode_timestep=0.0,
            decode_noise_scale=0.0,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="pil",
        ).frames[0]
    frames = list(frames)
    target_frames = generation.fps * 2
    frames += [frames[-1]] * (target_frames - len(frames))
    export_to_video(frames[:target_frames], str(output_path), fps=generation.fps)
    print(output_path.resolve())


if __name__ == "__main__":
    main()
