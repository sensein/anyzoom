"""The data-transfer-node job: owns the fetch cache, answers fetch requests and, optionally, fills the pool.

Run it as a Slurm job on `mit_data_transfer` (slurm/dtn_fetchd.sbatch). It holds the cache's writer lock, so there is
one per anyzoom root. Compute jobs that need objects outside the pool (evaluation on whole views, ad-hoc reads) use
`sources.fetch_mode: client` and talk to it through the request queue.
"""

from __future__ import annotations

import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from .cache.fetcher import Fetcher
from .cache.queue import RequestQueue
from .config import Config
from .sources.mirror import current_prefixes
from .storage import Layout


def make_fetcher(cfg: Config, mode: str | None = None) -> Fetcher:
    lay = Layout.from_config(cfg)
    lay.make()
    sizes = cfg.storage.sizes()
    local = {}
    if cfg.sources.use_mirror == "auto":
        from .config import resolve_path
        local = current_prefixes(resolve_path(cfg.sources.mirror_report))
    return Fetcher(mode or cfg.sources.fetch_mode, cache_root=lay.cache, cache_bytes=sizes["cache_bytes"],
                   pack_bytes=min(sizes["pack_bytes"], sizes["cache_bytes"] // 4), queue_root=lay.queue,
                   client_timeout_s=cfg.sources.client_timeout_s,
                   client_fallback_direct=cfg.sources.client_fallback_direct,
                   workers=cfg.sources.fetch_workers, local_prefixes=local)


def serve(cfg: Config, fill: bool = False, worker: int = 0, n_workers: int = 1, refresh_id: int = 0,
          max_blocks: int = 0, idle_exit_s: float = 0.0, log=print) -> None:
    lay = Layout.from_config(cfg)
    fetcher = make_fetcher(cfg, "writer")
    queue = RequestQueue(lay.queue)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    log(f"fetchd: cache {lay.cache} cap {fetcher.writer.max_bytes / 1e9:.0f} GB, "
        f"{len(fetcher.local_prefixes)} mirror copies in use, requeued {queue.requeue_stale_claims()} stale claims")

    filler = None
    fill_thread = None
    if fill:
        from .pool.fill import Filler
        filler = Filler(cfg, fetcher, lay.pool, worker=worker, n_workers=n_workers, refresh_id=refresh_id)
        filler.stop = stop
        fill_thread = threading.Thread(target=filler.run, kwargs={"max_blocks": max_blocks, "log": log}, daemon=True)
        fill_thread.start()

    def answer(req: dict) -> None:
        items = req["items"]
        try:
            fetcher.get_many(items)
            locations = [fetcher.locate(u, r) for u, r in items]
            queue.finish(req, {"ok": sum(loc is not None for loc in locations), "locations": locations})
        except Exception as exc:
            queue.finish(req, {"ok": 0, "locations": [None] * len(items), "error": repr(exc)})

    last_activity = time.monotonic()
    last_log = 0.0
    with ThreadPoolExecutor(max_workers=4) as pool:
        while not stop.is_set():
            reqs = queue.claim()
            for req in reqs:
                pool.submit(answer, req)
            if reqs:
                last_activity = time.monotonic()
            fetcher.writer.maybe_seal()
            if time.monotonic() - last_log > 300:
                queue.clean_done()
                log(f"fetchd: {fetcher.writer.stats()} queue {queue.depth()} counts {fetcher.counts}")
                last_log = time.monotonic()
            if fill_thread is not None and not fill_thread.is_alive():
                if max_blocks:
                    break
                fill_thread = None
            if idle_exit_s and fill_thread is None and time.monotonic() - last_activity > idle_exit_s:
                log("fetchd: idle, exiting")
                break
            time.sleep(0.2 if reqs else 1.0)
    stop.set()
    if fill_thread is not None:
        fill_thread.join(timeout=120)
    if filler is not None:
        filler.close()
    fetcher.close()
    log(f"fetchd: stopped; {fetcher.counts}")
