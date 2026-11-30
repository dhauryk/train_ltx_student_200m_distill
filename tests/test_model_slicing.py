import torch

from ltx09b.model import (
    _grouped,
    _slice_tensor,
    evenly_spaced_layers,
)


def test_evenly_spaced_24_of_28_keeps_endpoints():
    mapping = evenly_spaced_layers(24, 28)
    assert len(mapping) == 24
    assert mapping[0] == 0
    assert mapping[-1] == 27
    assert mapping == sorted(set(mapping))


def test_q_projection_uses_attention_rows_and_residual_columns():
    residual = torch.arange(1536)
    attention = torch.arange(512, 2048)
    ffn = torch.arange(6144)
    rows = torch.arange(2048).view(-1, 1).expand(2048, 2048)
    source = rows * 10000 + torch.arange(2048)
    sliced = _slice_tensor(
        "transformer_blocks.0.attn1.to_q.weight",
        source,
        torch.Size((1536, 1536)),
        residual,
        attention,
        ffn,
    )
    assert sliced[0, 0] == source[attention[0], residual[0]]
    assert sliced[-1, -1] == source[attention[-1], residual[-1]]


def test_adaln_group_selection_repeats_residual_indices():
    residual = torch.arange(1536)
    attention = torch.arange(1536)
    ffn = torch.arange(6144)
    source = torch.arange(6 * 2048)
    sliced = _slice_tensor(
        "time_embed.linear.bias",
        source,
        torch.Size((6 * 1536,)),
        residual,
        attention,
        ffn,
    )
    assert torch.equal(sliced, _grouped(residual, 6, 2048))
