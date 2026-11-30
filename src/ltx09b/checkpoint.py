from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from diffusers import LTXVideoTransformer3DModel


@dataclass
class TrainingCursor:
    update: int = 0
    microbatch: int = 0
    pack_id: str | None = None
    record_offset: int = 0
    phase: str = "repair"


@dataclass
class LoadedCheckpoint:
    cursor: TrainingCursor
    path: Path
    payload: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_tree(root: Path) -> None:
    for path in root.rglob("*"):
        if path.is_file():
            with path.open("rb") as handle:
                os.fsync(handle.fileno())


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
    }


class CheckpointManager:
    def __init__(self, root: Path, config_digest: str, keep: int = 2):
        self.root = root
        self.config_digest = config_digest
        self.keep = keep
        self.root.mkdir(parents=True, exist_ok=True)
        self._recover_transactions()

    def _recover_transactions(self) -> None:
        for path in self.root.glob("step_*.tmp"):
            shutil.rmtree(path, ignore_errors=True)
        for backup in self.root.glob("step_*.old"):
            target = backup.with_name(backup.name.removesuffix(".old"))
            if target.exists():
                shutil.rmtree(backup, ignore_errors=True)
            else:
                backup.replace(target)

    def committed(self) -> list[Path]:
        return sorted(
            path
            for path in self.root.iterdir()
            if path.is_dir()
            and re.fullmatch(r"step_\d{9}", path.name)
            and (path / "COMMITTED").exists()
        )

    def latest(self) -> Path | None:
        for path in reversed(self.committed()):
            if self._valid(path):
                return path
        return None

    def _valid(self, path: Path) -> bool:
        try:
            committed = json.loads(
                (path / "COMMITTED").read_text(encoding="utf-8")
            )
            if committed["config_digest"] != self.config_digest:
                return False
            hashes_path = path / "hashes.json"
            if not hashes_path.exists():
                return False
            hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
            return all(
                (path / name).exists() and _sha256(path / name) == digest
                for name, digest in hashes.items()
            )
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return False

    def save(
        self,
        student: LTXVideoTransformer3DModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        cursor: TrainingCursor,
        dataset_state: dict,
    ) -> Path:
        name = f"step_{cursor.update:09d}"
        target = self.root / name
        checkpoints = [
            path for path in self.committed() if path != target
        ]
        while len(checkpoints) >= self.keep:
            shutil.rmtree(checkpoints.pop(0))
        temporary = self.root / f"{name}.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        temporary.mkdir(parents=True)

        student.save_pretrained(
            temporary / "student",
            safe_serialization=True,
        )
        payload = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "cursor": asdict(cursor),
            "dataset_state": dataset_state,
            "config_digest": self.config_digest,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "versions": _runtime_versions(),
        }
        torch.save(payload, temporary / "training.pt")
        hashes = {
            str(path.relative_to(temporary)): _sha256(path)
            for path in temporary.rglob("*")
            if path.is_file()
        }
        (temporary / "hashes.json").write_text(
            json.dumps(hashes, indent=2),
            encoding="utf-8",
        )
        _fsync_tree(temporary)
        (temporary / "COMMITTED").write_text(
            json.dumps(
                {
                    "step": cursor.update,
                    "config_digest": self.config_digest,
                }
            ),
            encoding="utf-8",
        )
        _fsync_tree(temporary)
        backup = self.root / f"{name}.old"
        shutil.rmtree(backup, ignore_errors=True)
        if target.exists():
            target.replace(backup)
        temporary.replace(target)
        shutil.rmtree(backup, ignore_errors=True)
        latest_tmp = self.root / "LATEST.tmp"
        latest_tmp.write_text(name, encoding="utf-8")
        latest_tmp.replace(self.root / "LATEST")
        return target

    def referenced_pack_ids(self) -> set[str]:
        result: set[str] = set()
        for path in self.committed():
            if not self._valid(path):
                continue
            payload = torch.load(
                path / "training.pt",
                map_location="cpu",
                weights_only=False,
            )
            pack_id = payload["cursor"].get("pack_id")
            if pack_id is not None:
                result.add(pack_id)
        return result

    def oldest_retained_step(self) -> int:
        checkpoints = [
            path for path in self.committed() if self._valid(path)
        ]
        if not checkpoints:
            return 0
        return int(checkpoints[0].name.split("_")[1])

    def load(
        self,
        student: LTXVideoTransformer3DModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        device: torch.device,
    ) -> LoadedCheckpoint | None:
        path = self.latest()
        if path is None:
            return None
        restored = student.__class__.from_pretrained(
            path / "student",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        student.load_state_dict(restored.state_dict())
        payload = torch.load(
            path / "training.pt",
            map_location="cpu",
            weights_only=False,
        )
        if payload["config_digest"] != self.config_digest:
            raise RuntimeError("Checkpoint config does not match this run")
        optimizer.load_state_dict(payload["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
        return LoadedCheckpoint(
            cursor=TrainingCursor(**payload["cursor"]),
            path=path,
            payload=payload,
        )
