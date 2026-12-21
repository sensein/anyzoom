import pytest

torch = pytest.importorskip("torch")

from anyzoom.config import ModelConfig
from anyzoom.model.mae import MAE, make_mask
from anyzoom.model.vit import PhysicalRoPE, build_encoder, patchify

PATCHES = [[1, 8, 8], [4, 8, 8], [8, 8, 8]]


def test_patchify_shapes():
    x = torch.randn(2, 1, 16, 32, 32)
    t, grid = patchify(x, [4, 8, 8])
    assert grid == (4, 4, 4) and t.shape == (2, 64, 256)


def test_rope_depends_on_relative_physical_position():
    rope = PhysicalRoPE(64, 1.0, 10000.0)
    q = torch.randn(1, 1, 2, 64)
    k = torch.randn(1, 1, 2, 64)
    pos = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 20.0, 30.0]]])
    shift = torch.tensor([[[5.0, -7.0, 100.0]]])

    def score(p):
        a = rope.angles(p)
        return (rope.rotate(q, a)[..., 0, :] * rope.rotate(k, a)[..., 1, :]).sum()

    assert torch.allclose(score(pos), score(pos + shift), atol=1e-3)


def test_tube_mask_hides_whole_columns():
    idx = make_mask(3, (4, 16, 16), 0.75, "cpu")
    cols = idx % 256
    for b in range(3):
        _, counts = cols[b].unique(return_counts=True)
        assert (counts == 4).all()  # each kept column is kept at every z


@pytest.mark.parametrize("cond", [True, False])
def test_mae_trains_each_geometry(cond):
    mc = ModelConfig(dim=64, depth=2, heads=2, decoder_dim=32, decoder_depth=1, conditioning=cond)
    model = MAE(build_encoder(mc, PATCHES), PATCHES, 32, 1)
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    sp = torch.tensor([[2.5, 3.6, 2.5], [50.0, 50.0, 50.0]])
    for crop, patch in (([1, 32, 32], [1, 8, 8]), ([8, 32, 32], [4, 8, 8]), ([16, 16, 16], [8, 8, 8])):
        x = torch.rand(2, 1, *crop)
        loss, info = model(x, sp, torch.tensor([0.0, 3.0]), torch.tensor([1, 4]), patch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss) and info["visible"] < info["tokens"]


def test_encoder_output_changes_with_voxel_size():
    mc = ModelConfig(dim=64, depth=2, heads=2)
    enc = build_encoder(mc, PATCHES).eval()
    x = torch.rand(1, 1, 8, 16, 16)
    a, _ = enc(x, torch.tensor([[1.0, 1.0, 1.0]]), torch.tensor([0.0]), torch.tensor([0]), [4, 8, 8])
    b, _ = enc(x, torch.tensor([[100.0, 100.0, 100.0]]), torch.tensor([0.0]), torch.tensor([0]), [4, 8, 8])
    assert not torch.allclose(a, b)
