import torch
import torch.nn.functional as F

from anyzoom.published_probe import WIDE, block_mean, token_places, window


def test_window_is_zero_outside():
    x = torch.arange(1, 9.0).reshape(2, 2, 2)
    out = window(x, [-1, 0, 1], 3)
    assert out[1, 0, 0] == x[0, 0, 1]
    assert out[0].sum() == 0 and out.sum() == x[:, :, 1].sum()


def test_block_mean():
    x = torch.arange(64.0).reshape(4, 4, 4)
    assert block_mean(x, 2)[0, 0, 0] == x[:2, :2, :2].mean()


def test_token_places_read_the_value_at_the_token_center():
    """A ramp along z in fine voxels, averaged by 4: reading it at the places gives the positions of the token centers."""
    ramp = torch.arange(WIDE * 4.0)[:, None, None].expand(-1, 16, 16)
    small = ramp.reshape(WIDE, 4, 16, 16).mean(1).repeat_interleave(40, 1).repeat_interleave(40, 2)[:, :WIDE, :WIDE]
    at = token_places([80, 0, 0], 4, [0, 0, 0], 10, 8)
    got = F.grid_sample(small[None, None], at[None], align_corners=False)[0, 0, :, 0, 0]
    assert torch.allclose(got, 80 + torch.arange(10) * 8 + 3.5, atol=1e-3)
