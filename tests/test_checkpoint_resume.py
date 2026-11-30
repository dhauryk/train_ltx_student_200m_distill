from pathlib import Path

import torch
import torch.nn as nn

from ltx09b.checkpoint import CheckpointManager, TrainingCursor


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def save_pretrained(self, path: Path, safe_serialization: bool = True):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "model.pt")

    @classmethod
    def from_pretrained(
        cls,
        path: Path,
        torch_dtype=None,
        local_files_only: bool = True,
    ):
        model = cls()
        model.load_state_dict(
            torch.load(path / "model.pt", map_location="cpu", weights_only=True)
        )
        return model


def components(seed: int):
    torch.manual_seed(seed)
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return model, optimizer, scheduler, scaler


def update(model, optimizer, scheduler, step):
    x = torch.tensor([[step, step + 1, step + 2]], dtype=torch.float32)
    target = torch.tensor([[step / 10]], dtype=torch.float32)
    loss = torch.mean((model(x) - target) ** 2)
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def test_fault_injection_matches_uninterrupted_run(tmp_path):
    uninterrupted = components(7)
    for step in range(20):
        update(uninterrupted[0], uninterrupted[1], uninterrupted[2], step)

    first = components(7)
    for step in range(10):
        update(first[0], first[1], first[2], step)
    manager = CheckpointManager(tmp_path / "checkpoints", "config")
    manager.save(
        first[0],
        first[1],
        first[2],
        first[3],
        TrainingCursor(update=10),
        {"openvid_revision": "a", "finevideo_revision": "b"},
    )

    resumed = components(99)
    loaded = manager.load(
        resumed[0],
        resumed[1],
        resumed[2],
        resumed[3],
        torch.device("cpu"),
    )
    assert loaded is not None
    for step in range(10, 20):
        update(resumed[0], resumed[1], resumed[2], step)

    for expected, actual in zip(
        uninterrupted[0].parameters(),
        resumed[0].parameters(),
    ):
        assert torch.equal(expected, actual)


def test_same_step_checkpoint_can_be_replaced(tmp_path):
    model, optimizer, scheduler, scaler = components(3)
    manager = CheckpointManager(tmp_path / "checkpoints", "config")
    cursor = TrainingCursor(update=10, pack_id="pack-a", record_offset=4)
    manager.save(model, optimizer, scheduler, scaler, cursor, {})
    cursor.record_offset = 8
    manager.save(model, optimizer, scheduler, scaler, cursor, {})
    loaded = manager.load(
        model,
        optimizer,
        scheduler,
        scaler,
        torch.device("cpu"),
    )
    assert loaded.cursor.record_offset == 8
