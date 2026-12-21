import pytest
import zarr

from anyzoom.cache.fetcher import Fetcher
from anyzoom.cache.zarrstore import CachedHTTPStore
from anyzoom.sources.dandi import list_assets
from anyzoom.sources.ngff import read_pyramid

MRI = "https://dandiarchive.s3.amazonaws.com/zarr/7723d02f-1f71-4553-a7b0-47bda1ae8b42/"  # DANDI:000243 T2w


@pytest.mark.network
def test_000243_through_cache(tmp_path):
    f = Fetcher("writer", cache_root=tmp_path, cache_bytes=10**9, pack_bytes=10**7)
    g = zarr.open_group(store=CachedHTTPStore(MRI, f), mode="r")
    p = read_pyramid(g, MRI)
    assert p.levels[0].voxel_um == pytest.approx((50.0, 50.0, 50.0), rel=1e-6)
    a = g[p.levels[-1].path][:]
    fetched = f.counts["fetched"]
    b = g[p.levels[-1].path][:]
    assert (a == b).all() and f.counts["fetched"] == fetched  # second read is all cache
    f.close()


@pytest.mark.network
def test_list_assets_000243():
    assets = list_assets("000243")
    assert any(a.kind == "zarr" and a.path.endswith("T2w.ome.zarr") for a in assets)
