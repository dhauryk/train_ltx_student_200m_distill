from pathlib import Path

from ltx09b.state import StateDB


def test_shard_pack_commit_and_checkpoint_reconciliation(tmp_path):
    state = StateDB(tmp_path / "state.sqlite")
    state.register_shards(
        "openvid",
        "revision-a",
        [("000", "train/000.tar", "abc")],
    )
    pack_path = tmp_path / "pack.pt"
    pack_path.write_bytes(b"pack")
    state.commit_shard_packs(
        "openvid",
        "000",
        [
            {
                "pack_id": "pack-0",
                "path": pack_path,
                "sha256": "hash",
                "records": 8,
                "bytes": 4,
            }
        ],
        accepted_records=8,
    )
    assert state.ready_packs()[0]["pack_id"] == "pack-0"

    state.set_pack_status("pack-0", "leased")
    state.reconcile_checkpoint(3, [], "pack-0")
    assert state.get_pack("pack-0")["status"] == "ready"

    state.set_pack_status("pack-0", "consumed_pending_checkpoint", 4)
    state.reconcile_checkpoint(3, [], None)
    assert state.get_pack("pack-0")["status"] == "ready"

    state.set_pack_status("pack-0", "consumed_pending_checkpoint", 4)
    state.reconcile_checkpoint(4, ["pack-0"], None)
    assert state.get_pack("pack-0")["status"] == "reclaimable"
    state.close()


def test_metadata_roundtrip(tmp_path):
    state = StateDB(tmp_path / "state.sqlite")
    state.set_metadata("value", {"a": 1})
    assert state.get_metadata("value") == {"a": 1}
    state.close()
