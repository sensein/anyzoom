"""The compiled loader code against the torch code that it replaces."""

import multiprocessing

import numpy as np
import pytest
import torch

pytest.importorskip("numba")

from anyzoom.data import augment, fast  # noqa: E402
from anyzoom.data.dataset import crop_block  # noqa: E402
from anyzoom.sources.light import Light  # noqa: E402
from anyzoom.train.loop import Batches  # noqa: E402


def _block(shape, empty=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(6, 1.5, shape).clip(1, 65535).astype(np.uint16)
    x[rng.random(shape) < 0.02] = 0
    x[:, :, :int(shape[2] * empty)] = 0
    return x


@pytest.mark.parametrize("thin", ["z", "y", "x"])
@pytest.mark.parametrize("crop, region", [([1, 32, 32], [1, 50, 41]), ([8, 24, 24], [8, 24, 24]), ([8, 24, 24], [13, 31, 48]),
                                          ([20, 20, 20], [33, 40, 21]), ([1, 40, 40], [1, 40, 40])])
@pytest.mark.parametrize("empty", [0, 0.4])
def test_the_compiled_crop_is_the_same_to_the_rounding_of_half_precision(monkeypatch, thin, crop, region, empty):
    order = {"z": (0, 1, 2), "y": (1, 0, 2), "x": (2, 0, 1)}[thin]
    shape = np.empty(3, int)
    shape[list(order)] = np.array(region) + 3
    x, place = _block(tuple(shape), empty), ([1, 2, 3], region)
    got = crop_block(x, np.ones(3), crop, thin, None, place=place)
    monkeypatch.setattr(fast, "numba", None)
    want = crop_block(x, np.ones(3), crop, thin, None, place=place)
    assert got[0].dtype == torch.half and want[0].dtype == torch.float32
    assert np.array_equal(got[1], want[1]) and np.array_equal(got[2], want[2])
    a, b = got[0].numpy().astype(np.float64), want[0].clamp_max(65504).half().numpy().astype(np.float64)
    assert ((a == 0) == (b == 0)).all() and np.abs(a / np.maximum(b, 1) - b / np.maximum(b, 1)).max() < 1.1e-3
    assert (a == b).mean() > 0.99


@pytest.mark.parametrize("crop, region", [([1, 32, 32], [1, 32, 32]), ([8, 24, 24], [13, 31, 48])])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_a_bright_crop_keeps_its_detail(monkeypatch, crop, region, dtype):
    rng = np.random.default_rng(0)
    x = rng.normal(28000, 100, (16, 40, 60)).round().astype(dtype)
    x[2, 3:9, 4:30] = 0
    x[3:6] = 60000
    x[2, 12:16] = 1  # dark, but with data
    place = ([2, 1, 0], region)
    exact = crop_block(x.astype(np.float32), np.ones(3), crop, "z", None, place=place)[0]

    def loaded(offset, code):
        with monkeypatch.context() as m:
            m.setattr(fast, "numba", fast.numba if code == "compiled" else None)
            t, _, _, base = crop_block(x, np.ones(3), crop, "z", None, place=place, offset=offset)
        return augment.raw(t.half()[None], torch.from_numpy(augment.plain(base))[None])[0].float(), base
    (plain, zero), (got, base), (other, same) = loaded(False, "compiled"), loaded(True, "compiled"), loaded(True, "torch")
    near = (exact - 28000).abs() < 1000
    assert zero == 0 and base == same and abs(base - 28000) < 80
    assert ((got == 0) == (exact == 0)).all() and ((other == 0) == (exact == 0)).all() and (got[exact == base] > 0).all()
    assert (plain - exact)[near].abs().max() > 4 and (got - exact)[near].abs().max() <= 0.3
    assert (got - other)[near].abs().max() <= 0.51 and ((got - exact).abs() <= 16).all()
    if crop == region:
        assert torch.equal(got[near], exact[near])


def test_dim_crops_are_not_lowered():
    x = _block((8, 40, 40)) // 8 + 1
    a, b = (crop_block(x, np.ones(3), [4, 20, 20], "z", None, place=([0, 0, 0], [8, 40, 40]), offset=o) for o in (True, False))
    assert a[3] == 0 and torch.equal(a[0], b[0])


def _strip(place, rng):
    ny, nx = (s.stop - s.start for s in place[1:])
    v = [rng.normal(0, 0.2, n).astype(np.float32) for n in (ny, ny, 12, 12)]
    return place, (np.linspace(0, 500, place[0].stop - place[0].start, dtype=np.float32), v[0], v[1],
                   np.full((ny, nx), 1 / 480, np.float32), rng.normal(0, 0.05, (ny, nx)).astype(np.float32), np.float32(0.12),
                   np.float32(0.9), v[2], v[3], rng.random(ny).astype(np.float32) + 0.01,
                   rng.normal(0, 0.1, (ny, nx)).astype(np.float32))


@pytest.mark.parametrize("overlap", [False, True])
def test_the_compiled_light_is_the_same_to_one_count(overlap):
    x, rng = _block((20, 30, 40), 0.1), np.random.default_rng(1)

    whole = [slice(0, n) for n in x.shape]
    places = [(whole[0], slice(0, 20), whole[2]), (slice(2, 18), slice(12, 30), slice(3, 40))] if overlap else [tuple(whole)]
    strips = [_strip(p, rng) for p in places]
    got, want = fast.even(x, strips, 8.0), Light._apply(x, strips, 8.0)
    assert np.abs(got.astype(int) - want).max() <= 1 and (got == want).mean() > 0.999 and (got != x).mean() > 0.5
    assert ((got == 0) == (x == 0)).all()


def test_other_types_and_a_switch_use_torch(monkeypatch):
    assert fast.available(np.uint16) and not fast.available(np.float32) and not fast.available(">u2")
    monkeypatch.setattr(fast, "numba", None)
    assert not fast.available(np.uint16)


def test_a_run_that_asks_for_compiled_code_does_not_go_on_without_it(monkeypatch):
    assert fast.choose("") == fast.choose("compiled") == "compiled"
    monkeypatch.setattr(fast, "numba", fast.numba)  # put back afterwards
    assert fast.choose("torch") == fast.choose("") == "torch"
    with pytest.raises(SystemExit, match="needs numba"):
        fast.choose("compiled")
    with pytest.raises(SystemExit, match="not one of"):
        fast.choose("fast")


class _Code(torch.utils.data.IterableDataset):
    """Says which code a worker uses."""
    def __iter__(self):
        yield fast.choose("")


@pytest.mark.parametrize("start", ["fork", "forkserver", "spawn"])
@pytest.mark.parametrize("code", ["torch", "compiled"])
def test_workers_use_the_code_of_the_run(monkeypatch, start, code):
    before = multiprocessing.get_start_method(allow_none=True)
    monkeypatch.setattr(fast, "numba", fast.numba)
    fast.choose(code)
    try:
        multiprocessing.set_start_method(start, force=True)
        assert list(Batches(_Code(), 2, torch.device("cpu"))) == [code, code]
    finally:
        multiprocessing.set_start_method(before, force=True)


def test_workers_start_with_everything_compiled():
    fast.compile_all()
    kernels = (fast._run, fast._gather, fast._add_light, fast._even)
    before = [len(k.signatures) for k in kernels]
    whole = tuple(slice(0, n) for n in (6, 7, 8))
    for x in (_block((6, 7, 8)), np.frombuffer(_block((6, 7, 8)).tobytes(), np.uint16).reshape(6, 7, 8)):
        for thin in "zyx":
            crop_block(x, np.ones(3), [2, 4, 4], thin, [1.0, 1.4], np.random.default_rng(0))
        for place in (whole, (slice(1, 5), slice(0, 3), whole[2]), (whole[0], slice(2, 7), slice(3, 8))):
            fast.even(x, [_strip(place, np.random.default_rng(0))], 8.0)
    assert [len(k.signatures) for k in kernels] == before
