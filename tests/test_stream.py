"""Streaming reads of OME-Zarr over HTTP (anyzoom.checks.stream.StreamedZarr), from a small strip on a local server."""

import functools
import http.server
import threading
from collections import Counter

import numpy as np
import pytest

from anyzoom.checks.stream import StreamedZarr

CROP = (0, (0, 32), (0, 64), (0, 64))


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        self.server.asked[self.path] += 1
        if self.path in self.server.broken:
            self.send_error(self.server.broken[self.path])
        else:
            super().do_GET()

    def log_message(self, *args):
        pass


@pytest.fixture
def strip(tmp_path):
    """(address, voxels, server): zarr v2 with "/" in the chunk names, as DANDI:000108; chunk 1, 1, 1 of level 0 is not stored."""
    import zarr

    vol = np.random.default_rng(0).integers(1, 60000, (32, 64, 64)).astype("u2")
    vol[16:, 32:, 32:] = 0
    g = zarr.open_group(str(tmp_path / "zarr" / "a"), mode="w", zarr_format=2)
    for lv in range(2):
        g.create_array(
            str(lv),
            data=vol[None, None, :: 2**lv, :: 2**lv, :: 2**lv],
            chunks=(1, 1, 16, 32, 32),
            chunk_key_encoding={"name": "v2", "separator": "/"},
        )
    g.attrs["multiscales"] = [
        {
            "version": "0.4",
            "datasets": [
                {"path": str(lv), "coordinateTransformations": [{"type": "scale", "scale": [1, 1] + [2.0 * 2**lv] * 3}]}
                for lv in range(2)
            ],
        }
    ]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(tmp_path / "zarr")))
    server.asked, server.broken = Counter(), {}
    server.handle_error = lambda *args: None  # asking whether a chunk is there hangs up before its data
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/a", vol, server
    server.shutdown()
    server.server_close()


def test_a_crop_reads_only_the_chunks_under_it(strip):
    url, vol, server = strip
    z = StreamedZarr(url)
    assert [lv.shape for lv in z.levels] == [(1, 1, 32, 64, 64), (1, 1, 16, 32, 32)] and z.levels[1].spacing_um == (4.0,) * 3
    server.asked.clear()
    assert np.array_equal(z.crop(0, (3, 9), (40, 50), (1, 30)), vol[3:9, 40:50, 1:30])
    assert server.asked == {"/a/0/0/0/0/1/0": 1}


@pytest.mark.parametrize("end", ["", "/"])
def test_a_missing_chunk_reads_as_zeros_and_is_known(strip, end):
    url, vol, _ = strip
    z = StreamedZarr(url + end)
    assert np.array_equal(z.crop(*CROP), vol)
    assert z.has_chunk(0, (1, 1, 0)) and not z.has_chunk(0, (1, 1, 1))


def test_a_folder_with_any_name_opens(strip, tmp_path):
    folder = tmp_path / "zarr" / "a#1?"
    (tmp_path / "zarr" / "a").rename(folder)
    assert np.array_equal(StreamedZarr(str(folder)).crop(*CROP), strip[1])


@pytest.mark.parametrize("status", [403, 500, 503])
def test_an_error_of_the_server_is_not_read_as_zeros(strip, status):
    url, _, server = strip
    z = StreamedZarr(url)
    server.broken["/a/0/0/0/0/1/0"] = status
    with pytest.raises(Exception, match=str(status)):
        z.crop(*CROP)


def test_the_disk_cache_gives_the_same_voxels(strip, tmp_path):
    """Before, cached files were named by the last part of their address, so chunks of different places replaced each other."""
    url, vol, server = strip
    z = StreamedZarr(url, cache_dir=str(tmp_path / "cache"))
    assert np.array_equal(z.crop(*CROP), vol)
    server.asked.clear()
    assert np.array_equal(StreamedZarr(url, cache_dir=str(tmp_path / "cache")).crop(*CROP), vol)
    assert not [p for p in server.asked if p.startswith("/a/0/0/0") and p != "/a/0/0/0/1/1/1"]  # stored chunks come from disk


def test_the_disk_cache_stays_under_its_cap(strip, tmp_path):
    url, vol, _ = strip
    z = StreamedZarr(url, cache_dir=str(tmp_path / "cache"), cache_mb=0)
    for _ in range(2):
        assert np.array_equal(z.crop(*CROP), vol)
        assert not list((tmp_path / "cache").iterdir())
