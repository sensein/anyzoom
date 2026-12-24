"""Compiled crop, resample and light correction (numba), for loader workers.

`resample` reads the 16-bit block and writes the crop in half precision to where it is wanted, in one pass over the rows it needs.
It computes what `dataset.crop_block` does with `F.interpolate` (linear on every axis, `align_corners=False`, voxels without data
left out); the two agree to the rounding of half precision. `warp` does the same for a distorted crop (data/distort.py). `even`
does what `sources.light` does for a block, to one count (tests/test_fast.py). Without numba, or with ANYZOOM_NUMBA=0, the loader
uses the torch code.
"""

from __future__ import annotations

import os

import numpy as np

try:
    if os.environ.get("ANYZOOM_NUMBA", "1") == "0":
        raise ImportError
    import numba
except ImportError:
    numba = None


def choose(code: str) -> str:
    """Set the code for this process and its workers (`data.loader_code`), and return which one it is."""
    global numba
    if code not in ("", "compiled", "torch"):
        raise SystemExit(f"data.loader_code {code!r} is not one of: compiled, torch")
    if code == "compiled" and numba is None:
        raise SystemExit("data.loader_code=compiled needs numba (pip install 'anyzoom[train]') and not ANYZOOM_NUMBA=0")
    if code == "torch":
        numba = None
    return "compiled" if numba else "torch"


def start_worker(code: str, worker: int) -> None:
    """`worker_init_fn` of a loader. A worker that is not a fork of this process imports the module anew, so it has to be told."""
    choose(code)


def available(dtype) -> bool:
    return numba is not None and np.dtype(dtype) == np.uint16


def _axis(n: int, out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two source voxels of every voxel along one axis, and the weight of the second."""
    at = np.maximum((np.arange(out, dtype=np.float32) + 0.5) * np.float32(n / out) - 0.5, 0)
    a = at.astype(np.int64)
    return a, np.minimum(a + 1, n - 1), (at - a).astype(np.float32)


if numba is not None:
    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _to_half(row, out):
        """Half precision, rounded to even, of values that are 0 or at least 2**-14 in size. The bits are taken from each value
        and not from another view of the array, because the compiler may take two arrays of two types for separate memory."""
        for i in range(row.shape[0]):
            b = np.float32(min(abs(row[i]), np.float32(65504.0))).view(np.int32)
            h = (b >> 13) - np.int32(112 << 10)
            rest = b & np.int32(0x1FFF)
            h += np.int32((rest > 0x1000) | ((rest == 0x1000) & (h & 1 == 1)))
            out[i] = np.uint16(h * np.int32(b != 0) + np.int32(row[i] < 0) * np.int32(0x8000))

    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _lower(line, base):
        """Subtract `base` from voxels with data. One that would become 0, which means no data, gets the smallest number."""
        for i in range(line.shape[0]):
            v = line[i] - base
            line[i] = (v if v != 0 else np.float32(2**-14)) if line[i] != 0 else np.float32(0)

    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _run(flat, sz, sy, nx, z0, z1, wz, y0, y1, wy, x0, x1, wx, plain, base, row, has, line, out):
        one = np.float32(1)  # a plain 1 would make the arithmetic double precision
        for k in range(out.shape[0]):
            for j in range(out.shape[1]):
                ka, kb, ja, jb = z0[k] * sz, z1[k] * sz, y0[j] * sy, y1[j] * sy
                a, b = flat[ka + ja:ka + ja + nx], flat[ka + jb:ka + jb + nx]
                c, d = flat[kb + ja:kb + ja + nx], flat[kb + jb:kb + jb + nx]
                if plain:
                    for i in range(nx):
                        line[i] = np.float32(a[i])
                    if base:
                        _lower(line, base)
                    _to_half(line, out[k, j])
                    continue
                u, v = wy[j], wz[k]
                p, q, r, s = (one - u) * (one - v), u * (one - v), (one - u) * v, u * v
                least = np.uint16(65535)
                for i in range(nx):
                    least = min(least, a[i], b[i], c[i], d[i])
                for i in range(nx):
                    row[i] = p * np.float32(a[i]) + q * np.float32(b[i]) + r * np.float32(c[i]) + s * np.float32(d[i])
                for i in range(line.shape[0]):
                    line[i] = row[x0[i]] * (one - wx[i]) + row[x1[i]] * wx[i]
                if least == 0:  # do not mix voxels without data (0) into their neighbors
                    for i in range(nx):
                        has[i] = (p * np.float32(a[i] != 0) + q * np.float32(b[i] != 0) + r * np.float32(c[i] != 0)
                                  + s * np.float32(d[i] != 0))
                    for i in range(line.shape[0]):
                        share = has[x0[i]] * (one - wx[i]) + has[x1[i]] * wx[i]
                        line[i] = line[i] / share if share > np.float32(0.5) else np.float32(0)
                if base:
                    _lower(line, base)
                _to_half(line, out[k, j])

    @numba.njit(cache=False, nogil=True, boundscheck=False)
    def _gather(x, out):
        """A copy in order of memory, for a view whose last axis is not contiguous: blocks of 32 along the last two axes."""
        nz, ny, nx = x.shape
        for j in range(ny):
            for k0 in range(0, nz, 32):
                for i0 in range(0, nx, 32):
                    for i in range(i0, min(i0 + 32, nx)):
                        for k in range(k0, min(k0 + 32, nz)):
                            out[k, j, i] = x[k, j, i]


if numba is not None:
    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _add_light(g, weight, z, along, tilt, per_um, start, low, high, slope, base, w, taken):
        """Add w * (gain - taken) of one strip to a z plane, and w to its weights (`sources.light`)."""
        n, last = np.float32(slope.shape[0]), np.float32(slope.shape[0] - 1)
        for j in range(g.shape[0]):
            for i in range(g.shape[1]):
                deep = min(max(z * per_um[j, i] + start[j, i], low), high)
                t = min(max(deep * n - np.float32(0.5), np.float32(0)), last)
                k = np.int32(t)
                g[j, i] += w[j] * (deep * tilt[j] + along[j] + slope[k] * t + base[k] - taken[j, i])
                weight[j, i] += w[j]

    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _even(v, g, weight, background, out, m):
        """The plane `v` divided by the light: v * exp(-g / weight), with the background left out of it."""
        for j in range(g.shape[0]):
            for i in range(g.shape[1]):  # exp: a power of two, and a polynomial for the rest, to about 1e-7
                t = min(max(g[j, i] / max(weight[j, i], np.float32(1e-6)) * np.float32(-1.4426950408889634), np.float32(-120)),
                        np.float32(120))
                n = np.floor(t + np.float32(0.5))
                r = (t - n) * np.float32(0.6931471805599453)
                q = np.float32(1 / 120) + r * np.float32(1 / 720)
                q = np.float32(1 / 24) + r * q
                q = np.float32(1 / 6) + r * q
                q = np.float32(1) + r * (np.float32(1) + r * (np.float32(0.5) + r * q))
                m[i] = q * np.int32((np.int32(n) + np.int32(127)) << np.int32(23)).view(np.float32)
            for i in range(g.shape[1]):
                new = np.rint(min(max((np.float32(v[j, i]) - background) * m[i] + background, np.float32(1)), np.float32(65535)))
                out[j, i] = np.uint16(np.int32(new) * np.int32(v[j, i] != 0))


def even(block: np.ndarray, strips: list[tuple], background: float) -> np.ndarray:
    """A block (16 bits) with even light. `strips`: the place of each, and the arguments of `_add_light` from `z` on."""
    out, block = np.empty(block.shape, block.dtype), np.ascontiguousarray(block)
    (g, weight), m = np.empty((2, *block.shape[1:]), np.float32), np.empty(block.shape[2], np.float32)
    for k in range(len(block)):
        g[:], weight[:] = 0, 0
        for (sz, sy, sx), (z, *rest) in strips:
            if sz.start <= k < sz.stop:
                _add_light(g[sy, sx], weight[sy, sx], z[k - sz.start], *rest)
        _even(block[k], g, weight, np.float32(background), out[k], m)
    return out


def resample(x: np.ndarray, crop, out: np.ndarray, base: float = 0.0) -> None:
    """The region `x` (16 bits, thin axis first) at the size `crop`, less `base`, written to `out` (half precision)."""
    if x.strides[2] != x.itemsize:  # a yz view: the last axis is the block's second
        y = np.empty(x.shape, x.dtype)
        _gather(x, y)
        x = y
    line = np.empty(crop[2], np.float32)
    row = np.empty(x.shape[2], np.float32)
    ax = [v for n, c in zip(x.shape, crop) for v in _axis(n, c)]
    sz, sy = x.strides[0] // 2, x.strides[1] // 2
    # one contiguous row after the other, which the compiler turns into vector instructions
    flat = np.lib.stride_tricks.as_strided(x, ((x.shape[0] - 1) * sz + (x.shape[1] - 1) * sy + x.shape[2],), (2,))
    _run(flat, sz, sy, x.shape[2], *ax, tuple(x.shape) == tuple(crop), np.float32(base), row, np.empty_like(row), line,
         out.view(np.uint16))


if numba is not None:
    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _along(p, q, first, every, out):
        """A line between two points of the lattice, for up to `every` voxels from `first` on."""
        d = (q - p) / np.float32(every)
        for i in range(first, min(first + every, out.shape[0])):
            out[i] = p + d * np.float32(np.int32(i - first))

    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _read(flat, step, size, at, place, raw, out, share):
        """The means of the eight voxels around the points `at` (3, n), without those that hold no data (0), and their shares."""
        one, n = np.float32(1), at.shape[1]
        place[:] = 0
        for ax in range(3):  # `at` becomes the weight of the second voxel along each axis
            top, last, by = np.float32(size[ax] - 1), np.int32(max(size[ax] - 2, 0)), np.int32(step[ax])
            v = at[ax]
            for i in range(n):
                t = min(max(v[i], np.float32(0)), top)
                k = min(np.int32(t), last)
                v[i] = t - np.float32(k)
                place[i] += k * by
        dz, dy, dx = (step[0] if size[0] > 1 else 0), (step[1] if size[1] > 1 else 0), (step[2] if size[2] > 1 else 0)
        for i in range(n):
            p = np.int64(place[i])
            raw[0, i], raw[1, i], raw[2, i], raw[3, i] = flat[p], flat[p + dx], flat[p + dy], flat[p + dy + dx]
            p += dz
            raw[4, i], raw[5, i], raw[6, i], raw[7, i] = flat[p], flat[p + dx], flat[p + dy], flat[p + dy + dx]
        a, b, c, d, e, f, g, h = raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]
        ws, vs, us = at[0], at[1], at[2]
        least = np.uint16(65535)
        for i in range(n):
            least = min(least, a[i], b[i], c[i], d[i], e[i], f[i], g[i], h[i])
        for i in range(n):
            w, v, u = ws[i], vs[i], us[i]
            near = ((np.float32(a[i]) * (one - u) + np.float32(b[i]) * u) * (one - v)
                    + (np.float32(c[i]) * (one - u) + np.float32(d[i]) * u) * v)
            far = ((np.float32(e[i]) * (one - u) + np.float32(f[i]) * u) * (one - v)
                   + (np.float32(g[i]) * (one - u) + np.float32(h[i]) * u) * v)
            out[i] = near * (one - w) + far * w
        if least:
            share[:] = one
            return
        for i in range(n):
            w, v, u = ws[i], vs[i], us[i]
            near = ((np.float32(a[i] != 0) * (one - u) + np.float32(b[i] != 0) * u) * (one - v)
                    + (np.float32(c[i] != 0) * (one - u) + np.float32(d[i] != 0) * u) * v)
            far = ((np.float32(e[i] != 0) * (one - u) + np.float32(f[i] != 0) * u) * (one - v)
                   + (np.float32(g[i] != 0) * (one - u) + np.float32(h[i] != 0) * u) * v)
            share[i] = near * (one - w) + far * w

    @numba.njit(cache=False, nogil=True, fastmath={"contract"}, boundscheck=False)
    def _bend(flat, step, size, lattice, every, kind, base, out):
        one, zero, half = np.float32(1), np.float32(0), np.float32(0.5)
        channels, mz, my, mx = lattice.shape
        n = out.shape[2]
        row, place, raw = np.empty((channels, n), np.float32), np.empty(n, np.int32), np.empty((8, n), np.uint16)
        line, share = np.empty(n, np.float32), np.empty(n, np.float32)
        other, has = np.empty(n, np.float32), np.empty(n, np.float32)
        for k in range(out.shape[0]):
            k0, tz = k // every, np.float32(k % every) / np.float32(every)
            k1 = min(k0 + 1, mz - 1)
            for j in range(out.shape[1]):
                j0, ty = j // every, np.float32(j % every) / np.float32(every)
                j1 = min(j0 + 1, my - 1)
                for c in range(channels):
                    q = zero
                    for m in range(mx):
                        a = lattice[c, k0, j0, m] + (lattice[c, k1, j0, m] - lattice[c, k0, j0, m]) * tz
                        b = lattice[c, k0, j1, m] + (lattice[c, k1, j1, m] - lattice[c, k0, j1, m]) * tz
                        p, q = q, a + (b - a) * ty
                        if m:
                            _along(p, q, (m - 1) * every, every, row[c])
                    if (mx - 1) * every < n:
                        _along(q, q, (mx - 1) * every, every, row[c])
                first = last = True  # whether the row shows each of the two branches
                if channels > 3:
                    first, last = False, False
                    s, torn = row[6], row[7]
                    for i in range(n):  # the two numbers of `distort.Field.shares` become the weights of branch A and B
                        if kind == 1:
                            r, keep = min(max(s[i] + half, zero), one), np.float32(torn[i] >= 0)
                            wb = r * r * (np.float32(3) - np.float32(2) * r)
                            s[i], torn[i] = (one - wb) * keep, wb * keep
                        else:
                            wa = np.float32(s[i] < 0)
                            s[i], torn[i] = wa, (one - wa) * np.float32(torn[i] >= 0)
                        first |= s[i] > 0
                        last |= torn[i] > 0
                line[:] = 0
                share[:] = 0
                if first:
                    _read(flat, step, size, row[:3], place, raw, line, share)
                if channels > 3:
                    for i in range(n):
                        line[i] *= s[i]
                        share[i] *= s[i]
                    if last:
                        _read(flat, step, size, row[3:6], place, raw, other, has)
                        for i in range(n):
                            line[i] += other[i] * torn[i]
                            share[i] += has[i] * torn[i]
                for i in range(n):
                    line[i] = line[i] / share[i] if share[i] > half else zero
                if base:
                    _lower(line, base)
                _to_half(line, out[k, j])


def warp(x: np.ndarray, lattice: np.ndarray, every: int, kind: int, out: np.ndarray, base: float = 0.0) -> None:
    """The crop that `distort.Field.lattice` shows of the block `x` (16 bits, thin axis first), as `resample` writes it."""
    step = np.array(x.strides) // 2
    flat = np.lib.stride_tricks.as_strided(x, (int((np.array(x.shape) - 1) @ step) + 1,), (2,))
    _bend(flat, step, np.array(x.shape), lattice, every, kind, np.float32(base), out.view(np.uint16))


def compile_all() -> None:
    """Compile once in the parent process, so that forked workers start with the machine code. Arrays that are read-only (a
    decoded block) or cover a part of the rows are types of their own."""
    if numba is None:
        return
    x = np.ones((4, 4, 4), np.uint16)
    fixed = np.frombuffer(x.tobytes(), np.uint16).reshape(x.shape)
    row, plane, half, one = np.zeros(4, np.float32), np.zeros((4, 4), np.float32), np.zeros((4, 2), np.float32), np.float32(1)
    a = slice(0, 4)
    for v in (x, fixed):
        for order in ((0, 1, 2), (2, 0, 1)):
            resample(np.transpose(v, order), [2, 3, 2], np.zeros((2, 3, 2), np.float16))
            warp(np.transpose(v, order), np.zeros((8, 1, 1, 1), np.float32), 8, 0, np.zeros((1, 2, 2), np.float16))
        even(v, [((a, a, a), (row, row, row, plane, plane, one, one, row, row, row, plane)),
                 ((a, a, slice(0, 2)), (row, row, row, half, half, one, one, row, row, row, half))], 8.0)
