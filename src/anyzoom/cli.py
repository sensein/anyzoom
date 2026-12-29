"""Command line: `anyzoom <command> -c CONFIG [-c CONFIG2] [key=value ...]`.

  storage        show usage of the anyzoom root against the 2 TB budget
  assets         list the assets each configured dataset selects
  mirror-check   compare the ORCD DANDI mirror with the bucket for the selected assets
  fetchd         run the transfer-node job (fetch cache owner; --fill also fills the pool)
  channel-check  from any job, check that the transfer-node job's channel is reachable and authenticates
  ensure-fetchd  submit the transfer-node job if none is running or queued (jobs may submit jobs on ORCD)
  fill           fill the pool without serving requests
  pool           show pool contents
  sampling       crops and views of distinct tissue by dataset and voxel size, for the sampling of a config
  pin            fix a set of pool shards for training runs that are to be compared (data.shard_list)
  train          pretrain (needs the `train` extra)
  record         write the runs of an experiment into records/ (hashes, data, hardware; no hosts, job ids or paths)
  report         figures and a copy of a run's records without paths, for docs/runs (needs the `figures` extra)
  label          what is known about a crop, and labels from the tools that can run by themselves (docs/labeling-agent.md)
  bench          measure the filler, the loader or the model: anyzoom bench fill|loader|model -c CONFIG
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import sys
from pathlib import Path

from .config import load_config, resolve_path
from .units import format_bytes


def _cfg(args):
    return load_config(args.config, args.overrides)


def cmd_storage(args) -> int:
    from .storage import usage
    u = usage(_cfg(args))
    if args.json:
        print(json.dumps(u, indent=1))
    else:
        print(f"root {u['root']}: {format_bytes(u['total_bytes'])} of {format_bytes(u['max_bytes'])}")
        print(f"  cache {format_bytes(u['cache']['bytes'])} / {format_bytes(u['cache']['cap'])} ({u['cache']['packs']} packs)")
        print(f"  pool  {format_bytes(u['pool']['bytes'])} / {format_bytes(u['pool']['cap'])} "
              f"({u['pool']['shards']} shards, {u['pool']['blocks']} blocks)")
        print(f"  runs+logs+masks {format_bytes(u['runs_logs']['bytes'])} / {format_bytes(u['runs_logs']['reserve'])}")
        if u["over_budget"]:
            print("  OVER BUDGET")
    return 1 if u["over_budget"] else 0


def cmd_assets(args) -> int:
    from .pool.fill import dataset_probs, resolve_sources
    cfg = _cfg(args)
    sets = resolve_sources(cfg, planned=True)
    for s, p in zip(sets, dataset_probs(sets, cfg.pool.dataset_power, cfg.pool.min_share)):
        todo = sum(a.kind not in ("zarr", "converted") for a in s.assets)
        print(f"{s.name} ({s.modality}): {len(s.assets)} assets, {format_bytes(s.bytes)}, {', '.join(s.license.split(','))}, "
              f"{p:.1%} of the reads" + (f"; {todo} to be converted first (anyzoom convert)" if todo else ""))
        for a in s.assets[: args.show]:
            print(f"  {a.path}  {format_bytes(a.size)}  {a.url}")
    return 0


def cmd_mirror_check(args) -> int:
    from .sources.dandi import list_assets, load_partitions, select
    from .sources.mirror import check_assets
    cfg = _cfg(args)
    parts = load_partitions(args.partitions)
    assets = []
    for ds in cfg.sources.datasets:
        if ds.dandiset:
            sel = select(list_assets(ds.dandiset, ds.version, cfg.sources.s3_base), ds.include, ds.exclude,
                         ds.max_assets)
            assets += sel[: args.max_per_dataset] if args.max_per_dataset else sel
    results = check_assets(assets, parts, cfg.sources.mirror_root, sample=args.sample, workers=args.workers,
                           report=resolve_path(cfg.sources.mirror_report))
    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(json.dumps({"checked": len(results), "status": counts,
                      "report": str(resolve_path(cfg.sources.mirror_report))}, indent=1))
    for r in results[: args.show]:
        print(r["status"], r["asset"], {k: r[k] for k in ("sampled", "missing", "size_differs", "metadata_differs")
                                        if k in r})
    return 0


def cmd_fetchd(args) -> int:
    from .fetchd import serve
    serve(_cfg(args), fill=args.fill, worker=args.worker, n_workers=args.workers, refresh_id=args.refresh,
          max_blocks=args.max_blocks, idle_exit_s=args.idle_exit)
    return 0


def cmd_channel_check(args) -> int:
    import socket
    import time

    from .cache.channel import ChannelClient, ChannelError, channel_dir
    from .cache.fsutil import read_json
    from .storage import Layout
    cfg = _cfg(args)
    lay = Layout.from_config(cfg)
    ep = read_json(channel_dir(lay.root) / "endpoint.json")
    print(f"from {socket.gethostname()}: endpoint {ep}")
    client = ChannelClient(lay.root, timeout_s=30, tls_cert=cfg.sources.channel_tls_cert)
    try:
        t0 = time.time()
        h = client.health()
        print(f"reachable and authenticated in {1000 * (time.time() - t0):.0f} ms: {json.dumps(h)}")
        if args.url:
            t0 = time.time()
            data = client.get_many([(args.url, None)])[0]
            print(f"fetched {args.url}: {None if data is None else len(data)} bytes in {time.time() - t0:.2f} s")
        return 0
    except ChannelError as exc:
        print(f"channel not usable from this node ({exc}); clients will use the file queue")
        return 1


def cmd_ensure_fetchd(args) -> int:
    from .autostart import ensure_fetchd
    from .storage import Layout
    cfg = _cfg(args)
    ensure_fetchd(Layout.from_config(cfg), args.config, args.overrides, fill=not args.no_fill, dry_run=args.dry_run)
    return 0


def cmd_fill(args) -> int:
    from .fetchd import make_fetcher
    from .pool.fill import Filler
    from .storage import Layout
    cfg = _cfg(args)
    lay = Layout.from_config(cfg)
    fetcher = make_fetcher(cfg)
    filler = Filler(cfg, fetcher, lay.pool, worker=args.worker, n_workers=args.workers, refresh_id=args.refresh)
    filler.install_signals()
    try:
        filler.run(max_blocks=args.max_blocks)
    finally:
        filler.close()
        fetcher.close()
    return 0


def cmd_pool(args) -> int:
    from .pool.shards import pool_stats
    from .storage import Layout
    print(json.dumps(pool_stats(Layout.from_config(_cfg(args)).pool), indent=1))
    return 0


def cmd_label(args) -> int:
    from .label.place import Places
    from .label.run import read_crop, run
    from .label.tools import TOOLS
    if args.cards:
        for card, _ in TOOLS.values():
            lo, hi = card.voxel_um
            print(f"{card.name}: {', '.join(card.structures)}\n  {', '.join(card.modalities)}, {lo:g} to {hi:g} um"
                  f"\n  works: {card.works}\n  fails: {card.fails}\n  measured: {card.measured}\n  license: {card.license}"
                  f"\n  training data: {card.training_data}" + (f"\n  needs: {card.extra}" if card.extra else ""))
        return 0
    if not args.source or not args.box or args.level is None:
        raise SystemExit("give SOURCE, --level and --box, or --cards")
    places = Places(args.slabs, args.regions, args.medial_mm) if args.slabs and args.regions else None
    report = run(read_crop(args.source, args.level, args.box), args.out, args.structures, places)
    show = ("voxel_um", "field_mm", "image_shows", "place", "labels")
    print(json.dumps({k: report[k] for k in show if k in report}, indent=1))
    print(f"report.json and picture.png are in {args.out}")
    return 0


def cmd_finetune(args) -> int:
    from pathlib import Path

    import torch

    from . import finetune as ft
    from .evalsets import load_sets
    from .fetchd import make_fetcher
    from .model.reference import MODES
    from .storage import Layout
    cfg, plan = _cfg(args), ft.plan_from(args.plan)
    s = load_sets()[args.set]
    s.require(training=True)
    arms = {}
    for item in args.encoder:
        name, _, path = item.partition("=")
        if not path or name.endswith("-scratch"):
            raise SystemExit(f"--encoder {item}: give NAME=PATH")
        arms[name] = ft.encoder_from(path, cfg)
        arms[name + "-scratch"] = ft.scratch_of(path)
    if not arms:
        arms = ft.arms_of(cfg)
    modes = [m for m in args.modes if m in MODES.get(cfg.model.name, args.modes) or args.encoder]
    if not modes:
        raise SystemExit(f"{cfg.model.name} runs in the modes {MODES[cfg.model.name]} only")
    grid = [(arm, mode, f, seed, split) for f in args.fractions for seed in args.seeds for mode in modes
            for split in ft.donor_splits([c.specimen for c in s.cases]) for arm in arms]
    mine = grid[args.task::args.of]
    out = Path(args.out)
    names = [f"{s.id}-{arm}-{mode}-{f:g}-s{seed}-test-{split[0]}" for arm, mode, f, seed, split in mine]
    if args.list:
        print("\n".join(names))
        return 0
    todo = [(n, g) for n, g in zip(names, mine) if not (out / f"{n}.json").exists()]
    print(f"{len(todo)} of {len(mine)} cells to run ({len(grid)} in the grid)", flush=True)
    if not todo:
        return 0
    fetcher = make_fetcher(cfg, mode="direct")
    try:
        root = Layout.from_config(cfg).converted
        volumes = []
        for c in s.cases:
            v = s.open(c.specimen, fetcher, root, training=True)
            volumes.append(v.cached([plan.level], max(plan.crop) * max(v.pyramid.levels[plan.level].voxel_um)))
    finally:
        fetcher.close()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    for name, (arm, mode, f, seed, split) in todo:
        print(name, flush=True)
        result, kept, model = ft.run_one(volumes, arm, arms[arm], split, f, seed, mode, plan, device)
        ft.write_run(out, name, result, kept, model if args.keep_weights else None)
        print(f"  test Dice {result['test']['mean_dice']:.3f} with {result['train_units']} units", flush=True)
    return 0


def cmd_incontext_report(args) -> int:
    from pathlib import Path

    from .incontext import report
    print(report([json.loads(p.read_text()) for p in sorted(Path(args.dir).glob("*.json")) if p.name != "settings.json"]))
    return 0


def cmd_incontext(args) -> int:
    from dataclasses import asdict
    from pathlib import Path

    import torch

    from . import finetune as ft
    from . import incontext as ic
    from .evalsets import load_sets
    from .fetchd import make_fetcher
    from .storage import Layout
    out = Path(args.out)
    cfg, plan = _cfg(args), ft.plan_from(args.plan)
    s = load_sets()[args.set]
    s.require()
    if s.not_loadable or len(s.cases) < 2:
        raise SystemExit(f"{s.id}: {s.not_loadable or 'labels of one acquisition only, so examples and targets would share it'}")
    arms = {}
    for item in args.encoder:
        name, _, path = item.partition("=")
        if not path or name.endswith("-scratch"):
            raise SystemExit(f"--encoder {item}: give NAME=PATH")
        arms[name], arms[name + "-scratch"] = ft.encoder_from(path, cfg), ft.scratch_of(path)
    arms = arms or ft.arms_of(cfg)
    levels = sorted({plan.level, *(plan.level + x for x in args.example_level)})
    fetcher = make_fetcher(cfg, mode="direct")
    try:
        volumes = []
        for c in s.cases:
            v = s.open(c.specimen, fetcher, Layout.from_config(cfg).converted)
            if levels[0] < 0 or levels[-1] >= len(v.pyramid.levels):
                raise SystemExit(f"{c.image} has the levels 0 to {len(v.pyramid.levels) - 1}, not all of {levels}")
            volumes.append(v.cached(levels, max(plan.crop) * max(v.pyramid.levels[levels[-1]].voxel_um)))
    finally:
        fetcher.close()
    if args.export:
        print(f"{ic.export(volumes, plan, Path(args.export), args.views, args.draws, cfg)} cells written to {args.export}")
        return 0
    if args.score:
        name, _, folder = args.score.partition("=")
        results = ic.score_files(volumes, Path(folder), name, cfg)
        for i, r in enumerate(results):
            ft.write_run(out, f"{s.id}-{name}-{i}", r, [])
        print(f"{len(results)} results of {name}")
        return 0
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    chosen = out / "settings.json"
    if not chosen.exists():
        best, tried = ic.tune(volumes, arms, plan, device)
        chosen.write_text(json.dumps({"set": s.id, "encoders": sorted(arms), "chosen": asdict(best), "tried": tried}, indent=1))
    settings = ic.Settings(**json.loads(chosen.read_text())["chosen"])
    scope, parts = ic.splits(volumes, ft.units_of(volumes, plan)[0])
    for arm, i, n, d, shift in itertools.product(arms, range(len(parts)), args.views, range(args.draws), args.example_level):
        name = f"{s.id}-{arm}-n{n}-d{d}-level{shift:+d}-{i}"
        if (out / f"{name}.json").exists():
            continue
        r = ic.run_one(volumes, arm, arms[arm], parts[i], scope, n, d, plan, settings, device, shift)
        ft.write_run(out, name, r, [])
        print(f"{name}: Dice {r['test']['mean_dice']:.3f}", flush=True)
    return 0


def cmd_segment(args) -> int:
    from pathlib import Path

    import torch

    from . import segment as sg
    from .fetchd import make_fetcher
    from .finetune import restore
    from .train.loop import git_commit
    cfg = _cfg(args)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, trained, plan, ontology, run = restore(Path(args.decoder), args.encoder, device)
    source = sg.open_source(args.source, make_fetcher(cfg))
    levels = source.pyramid.levels
    if args.level is None:
        print(f"trained with voxels of {[round(v, 3) for v in run['voxel_um']]} um (thin axis first); the levels are")
        for lv in levels:
            print(f"  {lv.index}: {[round(v, 3) for v in lv.voxel_um]} um, {list(source.pyramid.spatial_shape(lv.index))} voxels")
        return 0
    box = [[int(x) for x in part.split(",")] for part in args.box] if args.box else None
    job = sg.Labeler(model, trained, plan, ontology, run["modality"], source, args.level, device, args.thin, args.overlap,
                     args.batch, box, sg.scored(run, levels[args.level].voxel_um))
    record = sg.record_of(Path(args.decoder), Path(args.encoder), run, args.source, git_commit())
    done = sg.segment(job, Path(args.out), record, args.task, args.of)
    print("complete" if done else "the blocks of the other tasks are not done yet")
    return 0


def cmd_finetune_report(args) -> int:
    from pathlib import Path

    from .finetune import report
    print(report([json.loads(p.read_text()) for p in sorted(Path(args.dir).glob("*.json"))]))
    return 0


def cmd_evalset(args) -> int:
    from .evalsets import load_sets, overlay
    from .fetchd import make_fetcher
    from .storage import Layout
    sets = load_sets()
    if not args.name:
        for s in sets.values():
            print(f"{s.id}: {s.modality}, {s.license}, {s.provenance} labels ({s.report_as}), {', '.join(s.roles)}, "
                  f"{', '.join(c.specimen for c in s.cases) or 'not loadable: ' + s.not_loadable}")
        return 0
    cfg = _cfg(args)
    s, fetcher = sets[args.name], make_fetcher(cfg, mode="direct")
    try:
        specimen = args.specimen or (s.cases[0].specimen if s.cases else "")
        v = s.open(specimen, fetcher, Layout.from_config(cfg).converted)
        w = v.view(**v.case.figure)
    finally:
        fetcher.close()
    share = {n: round(float((w.labels == i).mean()), 4) for i, n in enumerate(s.names)}
    print(json.dumps({"set": s.id, "specimen": specimen, **v.case.figure, "voxel_um": w.voxel_um, "known": float(w.known.mean()),
                      "share_of_voxels": share}, indent=1))
    if args.figure:
        from PIL import Image
        Image.fromarray(overlay(w)).save(args.figure)
    return 0


def cmd_verify(args) -> int:
    from .fetchd import make_fetcher
    from .pool.verify import verify_blocks
    from .storage import Layout
    cfg = _cfg(args)
    fetcher = make_fetcher(cfg, mode="direct")
    try:
        r = verify_blocks(cfg, fetcher, Layout.from_config(cfg).pool, args.blocks, args.filler, args.last_shard,
                          seed=args.seed)
    finally:
        fetcher.close()
    print(json.dumps(r, indent=1))
    return 1 if r["different"] else 0


def cmd_light_table(args) -> int:
    from .fetchd import make_fetcher
    from .pool.fill import Sampler, resolve_sources
    from .sources.light import build
    cfg = _cfg(args)
    pin = json.loads(Path(args.pin).read_text())
    index = json.loads(gzip.decompress(Path(args.pin).with_suffix(".index.gz").read_bytes()))["blocks"]
    out = {(p, o) for p, v in pin.get("left_out", {}).items() for o in v}
    metas = [m for p, o, _, m in index if (p, o) not in out] + [
        c["meta"] for k in ("validation", "heldout_region") for c in pin.get(k, [])]
    names = {m["asset"] for m in metas if m.get("modality") == "lightsheet" and "strips" in m}
    fetcher = make_fetcher(cfg, mode="direct")
    try:
        print(json.dumps(build(Sampler(cfg, resolve_sources(cfg), fetcher), args.corrections, names, args.out,
                               args.source, args.pin)))
    finally:
        fetcher.close()
    return 0


def _scale(item: str) -> tuple[str, list[float]]:
    """PATTERN=F or PATTERN=Z,Y,X"""
    pattern, _, text = item.rpartition("=")
    f = [float(x) for x in text.split(",")]
    if not pattern or len(f) not in (1, 3) or min(f) <= 0:
        raise SystemExit(f"--tissue-scale {item}: give PATTERN=F or PATTERN=Z,Y,X")
    return pattern, f * 3 if len(f) == 1 else f


def cmd_transfer_draw(args) -> int:
    from .fetchd import make_fetcher
    from .transfer import ENTRIES, draw
    cfg = _cfg(args)
    fetcher = make_fetcher(cfg)
    try:
        path = draw(cfg, fetcher, args.entry or ENTRIES, args.blocks, args.crops, args.workers)
    finally:
        fetcher.close()
    pin = json.loads(path.read_text())
    print(json.dumps({"list": str(path), "check": pin["check"], "validation": pin["validation_summary"]}, indent=1))
    return 0


def cmd_transfer(args) -> int:
    from pathlib import Path

    import torch

    from .transfer import score, table
    results = []
    for run in map(Path, args.runs):
        results.append(score(run, args.device or ("cuda" if torch.cuda.is_available() else "cpu")))
        (run / "transfer.json").write_text(json.dumps(results[-1], indent=1) + "\n")
    print(table(results))
    return 0


def cmd_compare(args) -> int:
    from pathlib import Path

    from .compare import read_run, rule, table, text
    known = {p: read_run(Path(p)) for p in dict.fromkeys([*args.runs, *args.reference, *args.setting, *args.noise])}
    print(table(list(known.values())))
    if bool(args.reference) != bool(args.setting):
        raise SystemExit("--reference and --setting belong together")
    if args.reference:
        try:
            r = rule(*([known[p] for p in x] for x in (args.reference, args.setting, args.noise or args.reference)), args.dice)
        except ValueError as exc:
            raise SystemExit(f"no verdict: {exc}") from exc
        print("\n" + text(args.name, r))
    return 0


def cmd_overfit(args) -> int:
    from pathlib import Path

    import torch

    from .transfer import score_training, table
    results = []
    for run in map(Path, args.runs):
        results.append(score_training(run, args.device or ("cuda" if torch.cuda.is_available() else "cpu"), args.crops))
        with open(run / "overfit.jsonl", "a") as f:
            f.write(json.dumps(results[-1]) + "\n")
    print(table(results, name="training"))
    return 0


def cmd_distorted(args) -> int:
    from pathlib import Path

    import torch
    import yaml

    from .transfer import score_distorted, table
    distort, results = yaml.safe_load(Path(args.distort).read_text())["data"]["distort"], []
    for run in map(Path, args.runs):
        results.append(score_distorted(run, distort, args.device or ("cuda" if torch.cuda.is_available() else "cpu")))
        with open(run / "distorted.jsonl", "a") as f:
            f.write(json.dumps(results[-1]) + "\n")
    print(table(results, name="distorted"))
    return 0


def cmd_pin(args) -> int:
    from pathlib import Path

    import yaml

    from .pool.pins import derive_pin, file_sha256, write_pin
    from .storage import Layout
    cfg = _cfg(args)
    if args.spec:
        path = derive_pin(Layout.from_config(cfg).pool, args.name, yaml.safe_load(Path(args.spec).read_text()), cfg.data)
    else:
        path = write_pin(Layout.from_config(cfg).pool, args.name, args.shards, args.check, args.workers, data=cfg.data,
                         crops=args.crops, exclude=args.exclude, tissue_scale=dict(map(_scale, args.tissue_scale)))
    pin = json.loads(path.read_text())
    shards = pin["shards"]
    per: dict[str, int] = {}
    for s in shards:
        for g, n in s["geometries"].items():
            per[g] = per.get(g, 0) + n
    print(json.dumps({"shard_list": str(path), "sha256": file_sha256(path), "shards": len(shards),
                      "bytes": sum(s["bytes"] for s in shards), "blocks": sum(s["blocks"] for s in shards),
                      "blocks_per_geometry": per, "check": pin.get("check", "not made"),
                      "excluded": pin.get("excluded", {}), "rescaled": pin.get("rescaled", {}),
                      "validation": pin["validation_summary"],
                      **({"heldout_region": pin["heldout_region_summary"]} if "heldout_region" in pin else {})}, indent=1))
    return 0


def cmd_sampling(args) -> int:
    from .data.dataset import _Crops
    from .data.sampling import Weights, table
    from .pool.pins import read_index
    from .storage import Layout
    cfg = _cfg(args)
    if not cfg.data.shard_list:
        raise SystemExit("the config names no pinned list (data.shard_list)")
    crops = _Crops(cfg.data, cfg.model.modalities, 0, cfg.sources.allowed_licenses, None)
    index = read_index(Layout.from_config(cfg).pool, resolve_path(cfg.data.shard_list), crops.usable)
    w = Weights(index, cfg.data, crops.rules)
    print(table(cfg.train.samples, {"blocks": None, **({"tissue": w} if cfg.data.sampling == "tissue" else {})}, w))
    return 0


def cmd_check_pool(args) -> int:
    from .pool.pins import check_pool
    from .storage import Layout
    cfg = _cfg(args)
    print(json.dumps(check_pool(Layout.from_config(cfg).pool, args.shards, args.workers, data=cfg.data), indent=1))
    return 0


def cmd_train(args) -> int:
    from .train.loop import main as train_main
    return train_main(args.config, args.overrides, print_run_dir=args.run_dir, print_config=args.print_config)


def cmd_licenses(args) -> int:
    from pathlib import Path

    from .release import check
    result = check([Path(p) for p in args.dirs])
    text = json.dumps(result, indent=1) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text, end="")
    return 1 if result["problems"] else 0


def cmd_card(args) -> int:
    from pathlib import Path

    from .release import card
    results = [json.loads(p.read_text()) for d in args.results for p in sorted(Path(d).glob("*.json"))]
    Path(args.out).write_text(card(Path(args.run), results))
    print(f"wrote {args.out}")
    return 0


def cmd_report(args) -> int:
    from pathlib import Path

    from .train.report import report
    print(json.dumps(report(Path(args.run), Path(args.out), args.ratio, args.examples), indent=1))
    return 0


def cmd_record(args) -> int:
    from .records import check, read_run, reconstruction, write_runs
    root, runs = Path(args.root), [Path(r) for r in args.runs]
    if args.numbers:
        for r in runs:
            print(json.dumps(reconstruction(r)))
        return 0
    if args.id:
        path = write_runs(runs, args.id, root)
        print(f"{path}: {len(runs)} runs")
    elif runs:
        for r in runs:
            print(json.dumps(read_run(r), indent=1))
        return 0
    bad = check(root)
    print("\n".join(bad) or "all records are valid")
    return 1 if bad else 0


def cmd_bench_fill(args) -> int:
    from .bench import bench_fill
    bench_fill(_cfg(args), args.dataset, blocks=args.blocks, assets=args.assets)
    return 0


def cmd_bench_loader(args) -> int:
    from .bench import bench_loader, bench_pinned
    if args.pinned:
        bench_pinned(_cfg(args), args.workers, seconds=args.seconds)
    else:
        bench_loader(_cfg(args), args.workers, seconds=args.seconds, batch_size=args.batch, geometries=args.geometry)
    return 0


def cmd_convert(args) -> int:
    from pathlib import Path

    from .convert import convert, convert_asset, is_nifti
    from .fetchd import make_fetcher
    from .heldout import HeldOut
    from .pool.fill import check_license
    from .sources.dandi import dandiset_license, list_assets, select
    from .storage import Layout, reserve_bytes
    if bool(args.file) == bool(args.config) or bool(args.file) != bool(args.out):
        raise SystemExit("give either --config, or --file and --out")
    if args.file:
        print(convert(Path(args.file), Path(args.out), labels=args.labels))
        return 0
    cfg = _cfg(args)
    lay, heldout = Layout.from_config(cfg), HeldOut.load()
    reserve = cfg.storage.sizes()["runs_reserve_bytes"]
    fetcher = make_fetcher(cfg)
    try:
        for ds in cfg.sources.datasets:
            name = ds.name or ds.dandiset
            if not ds.dandiset or (args.dataset and name not in args.dataset):
                continue
            check_license(name, dandiset_license(ds.dandiset, ds.version, cfg.sources.s3_base), cfg.sources.allowed_licenses)
            assets = select(list_assets(ds.dandiset, ds.version, cfg.sources.s3_base), ds.include, ds.exclude)
            assets, removed = heldout.split([a for a in assets if is_nifti(a.path)])
            for entry, n in removed.items():
                print(f"{name}: {n} assets not converted, held out ({entry})")
            for a in assets:
                if reserve_bytes(lay) > 0.9 * reserve:
                    print(f"stopping: runs, logs, masks and converted data use over 90 % of {reserve / 1e9:.0f} GB")
                    return 1
                print(f"{a.name} -> {convert_asset(a, lay.converted, fetcher)}", flush=True)
    finally:
        fetcher.close()
    return 0


def cmd_export(args) -> int:
    import json
    from pathlib import Path

    import torch

    from .export import check, export, pool_crops
    from .model import build_encoder, load_encoder
    cfg = _cfg(args)
    if args.encoder:
        encoder, trained = load_encoder(args.encoder)
        cfg.model, cfg.data = trained.model, trained.data
    else:
        torch.manual_seed(cfg.train.seed)
        encoder = build_encoder(cfg.model, [g.patch for g in cfg.data.geometries])
        print("no --encoder given: random weights, for timing and parity only")
    out = Path(args.out)
    manifest = export(encoder, cfg, out, args.precision or ["fp32", "fp16"], args.tokens)
    if args.pool_crops:
        rows = check(encoder, manifest, out, pool_crops(cfg, args.pool_crops))
        print("\n".join(json.dumps(r) for r in rows))
        if any(r["difference"] >= 1e-3 for r in rows if "fp32" in r["file"]):
            return 1
    return 0


def cmd_bench_model(args) -> int:
    from .bench import bench_model
    bench_model(_cfg(args), args.size or ["vit_s", "vit_b", "vit_l"], seconds=args.seconds, max_batch=args.max_batch,
                start_batch=args.start_batch, compiled={"both": [False, True], "off": [False], "on": [True]}[args.compile])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="anyzoom", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, parent=sub, **kw):
        sp = parent.add_parser(name, **kw)
        sp.add_argument("--config", "-c", required=True, action="append",
                        help="config file; repeat to merge several, later ones win")
        sp.add_argument("overrides", nargs="*", help="key.sub=value")
        sp.set_defaults(fn=fn)
        return sp

    s = add("storage", cmd_storage)
    s.add_argument("--json", action="store_true")
    s = add("assets", cmd_assets)
    s.add_argument("--show", type=int, default=3)
    s = add("mirror-check", cmd_mirror_check)
    s.add_argument("--sample", type=int, default=200, help="objects sampled per Zarr store")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--max-per-dataset", type=int, default=0)
    s.add_argument("--partitions", default=None, help="partitions.json of the mirror (default: the live one on ORCD)")
    s.add_argument("--show", type=int, default=10)
    for name, fn in (("fetchd", cmd_fetchd), ("fill", cmd_fill)):
        s = add(name, fn)
        s.add_argument("--worker", type=int, default=0)
        s.add_argument("--workers", type=int, default=1, help="number of fillers sharing the pool cap")
        s.add_argument("--refresh", type=int, default=0, help="pool refresh id: a new id draws a new sequence of blocks")
        s.add_argument("--max-blocks", type=int, default=0)
        if name == "fetchd":
            s.add_argument("--fill", action="store_true", help="also fill the pool")
            s.add_argument("--idle-exit", type=float, default=0.0, help="exit after this many idle seconds")
    s = add("channel-check", cmd_channel_check)
    s.add_argument("--url", default="", help="also fetch this URL through the channel")
    s = add("ensure-fetchd", cmd_ensure_fetchd)
    s.add_argument("--no-fill", action="store_true", help="start the daemon without filling the pool")
    s.add_argument("--dry-run", action="store_true")
    add("pool", cmd_pool)
    s = add("verify", cmd_verify, help="read random blocks of the pool again from the source and compare them")
    s.add_argument("--blocks", type=int, default=600, help="number of blocks to compare")
    s.add_argument("--filler", type=int, help="only the shards of this filler (w00, w01, ...)")
    s.add_argument("--last-shard", type=int, help="only shards up to this number, the last part of the file name")
    s.add_argument("--seed", type=int, default=0)
    s = add("light-table", cmd_light_table, help="write the file for data.even_light: the light correction of the slabs of a pin")
    s.add_argument("--pin", required=True, help="a file from `anyzoom pin`; only its slabs are opened")
    s.add_argument("--corrections", required=True, help="datasets/000108/illumination of a clone of sensein/allineate")
    s.add_argument("--source", required=True, help="where the corrections come from, e.g. sensein/allineate@<commit>")
    s.add_argument("--out", required=True)
    s = add("pin", cmd_pin)
    s.add_argument("--name", required=True, help="name of the list, written to <root>/pool/pins/<name>.json")
    s.add_argument("--spec", help="derive the list from an older one, with regions and stores left out as in this file "
                                  "(configs/pins/); the other options are then not used")
    s.add_argument("--shards", type=int, default=0, help="number of newest shards to pin (default: all)")
    s.add_argument("--check", action="store_true",
                   help="read every block and leave those out that lack the data their tissue mask promises")
    s.add_argument("--workers", type=int, default=0, help="processes for --check (default: all allotted cores)")
    s.add_argument("--exclude", action="append", default=[],
                   help="leave out assets that match, e.g. 'dandi:000108/sub-mEhm/*'; repeat for several")
    s.add_argument("--tissue-scale", action="append", default=[], metavar="PATTERN=F",
                   help="the tissue of matching assets was expanded by this factor, or by z,y,x; for blocks stored without it")
    s.add_argument("--crops", type=int, default=2000, help="validation crops to choose (configs/validation.yaml)")
    s = add("transfer-draw", cmd_transfer_draw, help="read blocks of held-out tissue and choose the crops for `transfer`, once")
    s.add_argument("--entry", action="append", help="id in configs/heldout.yaml; repeat (default: as in docs/pilot-analysis.md)")
    s.add_argument("--blocks", type=int, default=1500)
    s.add_argument("--crops", type=int, default=1000)
    s.add_argument("--workers", type=int, default=0, help="processes (default: all allotted cores)")
    s = sub.add_parser("transfer", help="reconstruction loss of finished runs on held-out tissue, against their validation crops")
    s.add_argument("runs", nargs="+", help="run directories; each gets a transfer.json")
    s.add_argument("--device", default="", help="cuda or cpu (default: cuda if there is one)")
    s.set_defaults(fn=cmd_transfer)
    s = sub.add_parser("overfit", help="loss of the newest checkpoint on blocks it trains on, against the validation crops, both "
                       "without augmentation; can be used while the run goes on")
    s.add_argument("runs", nargs="+", help="run directories; each gets a line in overfit.jsonl")
    s.add_argument("--crops", type=int, default=2000, help="number of training blocks to score, one crop from each")
    s.add_argument("--device", default="", help="cuda or cpu (default: cuda if there is one)")
    s.set_defaults(fn=cmd_overfit)
    s = sub.add_parser("compare", help="score R of runs, and whether a setting replaces the reference (docs/pilot-analysis.md)")
    s.add_argument("runs", nargs="*", help="run directories for the table")
    s.add_argument("--reference", nargs="+", default=[], help="runs of the reference; paired with the setting by seed")
    s.add_argument("--setting", nargs="+", default=[], help="runs of the setting that may replace it")
    s.add_argument("--noise", nargs="+", default=[], help="the three runs of 3 M crops with the present sampling that give "
                   "the noise; can be left out if they are the reference")
    s.add_argument("--dice", type=float, help="change of the probe's mean Dice on the development donors, if it can be used")
    s.add_argument("--name", default="Setting", help="name of the setting in the text")
    s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("distorted", help="loss of the newest checkpoint on distorted copies of the validation crops, against the "
                       "crops themselves")
    s.add_argument("runs", nargs="+", help="run directories; each gets a line in distorted.jsonl")
    s.add_argument("--distort", default="configs/distort.yaml", help="the strengths, the same for all runs that are compared")
    s.add_argument("--device", default="", help="cuda or cpu (default: cuda if there is one)")
    s.set_defaults(fn=cmd_distorted)
    add("sampling", cmd_sampling, help="how often the blocks of a pinned list are used, by dataset and voxel size")
    s = add("check-pool", cmd_check_pool, help="count the blocks that `pin --check` would leave out")
    s.add_argument("--shards", type=int, default=0, help="number of newest shards to read (default: all)")
    s.add_argument("--workers", type=int, default=0, help="processes (default: all allotted cores)")
    s = add("train", cmd_train)
    s.add_argument("--run-dir", action="store_true", help="print the run directory and exit")
    s.add_argument("--print-config", action="store_true")
    s = sub.add_parser("report", help="a run's figures and records without paths, for docs/runs")
    s.add_argument("run", help="run directory")
    s.add_argument("--out", required=True, help="directory to write to, e.g. docs/runs/<run>")
    s.add_argument("--ratio", type=float, default=0.75, help="mask ratio of the reconstructions")
    s.add_argument("--examples", type=int, default=2, help="crops shown for each dataset and geometry")
    s.set_defaults(fn=cmd_report)
    s = sub.add_parser("record", help="write the runs of an experiment into records/, or check all records (without a run)")
    s.add_argument("runs", nargs="*", help="run directories")
    s.add_argument("--id", help="the experiment: records/experiments/<id>.yaml, made if it is not there")
    s.add_argument("--numbers", action="store_true", help="print the last validation of each run, for a result; writes nothing")
    s.add_argument("--root", default=".", help="clone of the repository")
    s.set_defaults(fn=cmd_record)
    s = sub.add_parser("licenses", help="the licenses of all data, labels and weights that went into runs; exit code 1 if one is "
                       "not free of non-commercial, no-derivatives and share-alike terms, or not stated")
    s.add_argument("dirs", nargs="+", help="run directories, or directories of anyzoom finetune")
    s.add_argument("--out", help="JSON file to write, to be committed with a release")
    s.set_defaults(fn=cmd_licenses)
    s = sub.add_parser("card", help="the model card of a finished run, from its records")
    s.add_argument("run", help="directory of the run")
    s.add_argument("--results", nargs="*", default=[], help="directories of anyzoom finetune with its encoder")
    s.add_argument("--out", required=True, help="Markdown file to write")
    s.set_defaults(fn=cmd_card)
    s = sub.add_parser("label", help="what is known about a crop, and labels from the tools that can run by themselves")
    s.add_argument("source", nargs="?", help="dandiset:path; a path without a chunk is a whole slab, joined from its strips")
    s.add_argument("--level", type=int)
    s.add_argument("--box", type=int, nargs=6, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"), help="in voxels of the level")
    s.add_argument("--structures", nargs="*", default=[],
                   help="nucleus_soma, vessel_segment, tissue, regions")
    s.add_argument("--out", default="label-out")
    s.add_argument("--slabs", help="slabs.json of the stack model of sensein/allineate")
    s.add_argument("--regions", help="SynthSeg result on the MRI of sub-MITU01 (scripts/label/synthseg_mri.py)")
    s.add_argument("--medial-mm", type=float, help="the side of this R coordinate that is tissue, for a mirrored hemisphere")
    s.add_argument("--cards", action="store_true", help="list the tools and where they work")
    s.set_defaults(fn=cmd_label)
    bench = sub.add_parser("bench").add_subparsers(dest="what", required=True)
    s = add("fill", cmd_bench_fill, bench, help="blocks/s and time per stage for each dataset")
    s.add_argument("--dataset", action="append", default=[], help="only this dataset; repeat for several")
    s.add_argument("--blocks", type=int, default=200, help="blocks per dataset and case")
    s.add_argument("--assets", type=int, default=8, help="assets drawn per dataset")
    s = add("loader", cmd_bench_loader, bench, help="crops/s against the number of workers; needs a filled pool")
    s.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    s.add_argument("--geometry", action="append", default=[])
    s.add_argument("--seconds", type=float, default=10.0)
    s.add_argument("--batch", type=int, default=64)
    s.add_argument("--pinned", action="store_true",
                   help="the loader of a run over data.shard_list, with reads from storage; use --seconds 60 or more")
    s = add("model", cmd_bench_model, bench, help="samples/s and peak memory on synthetic batches")
    s.add_argument("--size", action="append", default=[],
                   help="vit_s, vit_b, vit_l, resenc_l, hier, or config for the model in the config")
    s.add_argument("--seconds", type=float, default=10.0)
    s.add_argument("--start-batch", type=int, default=16)
    s.add_argument("--max-batch", type=int, default=4096)
    s.add_argument("--compile", choices=["both", "on", "off"], default="both")
    s = sub.add_parser("convert", help="NIfTI assets as OME-Zarr, so that they can be sampled; needs the extra `nifti`")
    s.add_argument("--config", "-c", action="append", default=[], help="convert the NIfTI assets that its datasets select")
    s.add_argument("--dataset", action="append", default=[], help="only this dataset; repeat for several")
    s.add_argument("--file", help="convert this file instead")
    s.add_argument("--out", help="with --file: the store to write")
    s.add_argument("--labels", action="store_true", help="with --file: a label map, reduced without averaging")
    s.add_argument("overrides", nargs="*", help="key.sub=value")
    s.set_defaults(fn=cmd_convert)
    s = add("export", cmd_export, help="write an encoder as ONNX graphs for a browser and check them; needs the extra `export`")
    s.add_argument("--encoder", help="encoder.pt of a finished run; without it, random weights for the model in the config")
    s.add_argument("--out", required=True, help="directory for the graphs, a manifest and test cases")
    s.add_argument("--precision", action="append", choices=["fp32", "fp16"], default=[])
    s.add_argument("--tokens", type=int, default=1024, help="tokens of the test case of a ViT")
    s.add_argument("--pool-crops", type=int, default=0, help="also check this many crops per geometry from the block pool")
    s = add("finetune", cmd_finetune, help="label efficiency of encoders against the same architecture from random weights")
    s.add_argument("--set", required=True, help="an evaluation set (anyzoom evalset)")
    s.add_argument("--encoder", action="append", default=[], metavar="NAME=PATH",
                   help="encoder.pt of a finished run; without any, the model of the config: a reference, or random weights, "
                        "or published ones (model.init) and random ones")
    s.add_argument("--out", required=True, help="directory for the results; finished cells are skipped")
    s.add_argument("--fractions", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.25, 1.0])
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--modes", nargs="+", choices=["frozen", "full"], default=["frozen", "full"])
    s.add_argument("--plan", nargs="+", default=[], metavar="KEY=VALUE", help="fields of finetune.Plan, e.g. steps=500")
    s.add_argument("--task", type=int, default=0, help="run only the cells of this part of --of parts (a Slurm array)")
    s.add_argument("--of", type=int, default=1)
    s.add_argument("--list", action="store_true", help="print the cells of this part and stop")
    s.add_argument("--keep-weights", action="store_true", help="about 0.4 GB per run for a ViT-B")
    s.add_argument("--device", default="")
    s = add("incontext", cmd_incontext, help="labels from a few example views with a frozen encoder, without training")
    s.add_argument("--set", required=True, help="an evaluation set (anyzoom evalset)")
    s.add_argument("--encoder", action="append", default=[], metavar="NAME=PATH", help="encoder.pt of a finished run")
    s.add_argument("--out", required=True, help="directory of the results; finished cells are skipped")
    s.add_argument("--views", type=int, nargs="+", default=[1, 2, 4, 8], help="numbers of example views")
    s.add_argument("--draws", type=int, default=3)
    s.add_argument("--example-level", type=int, nargs="+", default=[0], metavar="N",
                   help="levels of the examples relative to the targets, e.g. -1 0 1")
    s.add_argument("--plan", nargs="+", default=[], metavar="KEY=VALUE", help="fields of finetune.Plan, e.g. level=1")
    s.add_argument("--export", metavar="DIR", help="write the views for another program and stop (scripts/segmento)")
    s.add_argument("--score", metavar="NAME=DIR", help="score the labels that another program has written there")
    s.add_argument("--device", default="")
    s = sub.add_parser("incontext-report", help="tables of all results in a directory of anyzoom incontext")
    s.add_argument("dir")
    s.set_defaults(fn=cmd_incontext_report)
    s = add("segment", cmd_segment, help="label a whole volume with a decoder of anyzoom finetune, as an OME-Zarr label image")
    s.add_argument("--encoder", required=True, help="encoder.pt that the decoder was trained on")
    s.add_argument("--decoder", required=True, help="NAME.pt of anyzoom finetune --keep-weights, with NAME.json beside it")
    s.add_argument("--source", required=True, help="dandi:<dandiset>/<path>, or the address or directory of an OME-Zarr image")
    s.add_argument("--out", required=True, help="directory of the result, e.g. labels.ome.zarr")
    s.add_argument("--level", type=int, help="pyramid level to label; without it the levels are listed")
    s.add_argument("--box", nargs=2, metavar=("START", "END"), help="only this part of the level, as z,y,x z,y,x in its voxels")
    s.add_argument("--thin", choices=["z", "y", "x"], default="z", help="the thin axis of crops that are not cubes")
    s.add_argument("--overlap", type=float, default=0.25, help="share of a crop that overlaps the next one")
    s.add_argument("--batch", type=int, default=8)
    s.add_argument("--task", type=int, default=0, help="label only the blocks of this part of --of parts (a Slurm array)")
    s.add_argument("--of", type=int, default=1)
    s.add_argument("--device", default="")
    s = sub.add_parser("finetune-report", help="tables of all results in a directory of anyzoom finetune")
    s.add_argument("dir")
    s.set_defaults(fn=cmd_finetune_report)
    s = add("evalset", cmd_evalset, help="list the labeled sets of configs/eval, or draw the labels of one over the image")
    s.add_argument("--name", help="the set; without it all sets are listed")
    s.add_argument("--specimen")
    s.add_argument("--figure", help="image file to write; needs Pillow")
    args, rest = p.parse_known_args(argv)
    # argparse does not accept `key=value` after an option when others came before it
    if any(r.startswith("-") or "=" not in r for r in rest) or (rest and not hasattr(args, "overrides")):
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    if rest:
        args.overrides = [*args.overrides, *rest]
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
