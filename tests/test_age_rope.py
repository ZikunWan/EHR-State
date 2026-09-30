"""Run from the EHR-State code directory: python tests/test_age_rope.py."""

import torch

from ehr_state.models.ehr_encoder.attention import _apply_rotary, age_rotary_embedding
from ehr_state.models.ehr_encoder.config import EHREncoderConfig
from ehr_state.models.ehr_encoder.encoder import EHRTransformer


def test_age_rope():
    query = torch.tensor([[[[1.0, 0.5, -0.5, 1.0], [0.25, 1.0, 0.5, -1.0]]]])
    key = query.flip(-2)

    def score(ages):
        sin, cos = age_rotary_embedding(ages, 4, 10000.0)
        rotated_q = _apply_rotary(query, sin, cos)
        rotated_k = _apply_rotary(key, sin, cos)
        return (rotated_q[:, :, 1] * rotated_k[:, :, 0]).sum(-1)

    torch.testing.assert_close(score(torch.tensor([[10.0, 30.0]])), score(torch.tensor([[20.0, 40.0]])))
    assert not torch.allclose(score(torch.tensor([[10.0, 30.0]])), score(torch.tensor([[10.0, 31.0]])))

    config = EHREncoderConfig(text_dim=8, dim=16, heads=2, kv_heads=1, depth=1, mlp_dim=32, position_encoding="age_rope")
    model = EHRTransformer(config).eval()
    zeros = torch.zeros(1, 2, 8)
    items = zeros.clone()
    items[:, 1, 0] = 1.0
    numeric = torch.zeros(1, 2)
    ids = torch.zeros(1, 2, dtype=torch.long)

    def encode(ages):
        return model(items, zeros, zeros, ages, numeric, numeric, ids, seq_mask=torch.ones_like(numeric))

    first = encode(torch.tensor([[10.0, 30.0]]))
    second = encode(torch.tensor([[10.0, 31.0]]))
    torch.testing.assert_close(first[:, 0], second[:, 0])
    assert not torch.allclose(first[:, 1], second[:, 1])
    assert EHREncoderConfig().position_encoding == "time_sinusoidal"

    if torch.cuda.is_available():
        model = model.cuda().train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(
                items.cuda(), zeros.cuda(), zeros.cuda(),
                torch.tensor([[10.0, 30.0]], device="cuda"),
                numeric.cuda(), numeric.cuda(), ids.cuda(),
                cu_seqlens=torch.tensor([0, 2], device="cuda", dtype=torch.int32),
                packed_max_seqlen=torch.tensor(2),
            )
        output.float().sum().backward()
        assert torch.isfinite(output).all()


if __name__ == "__main__":
    test_age_rope()
