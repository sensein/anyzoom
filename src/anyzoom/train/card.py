"""The text that goes with the encoder of a finished run (`MODEL_CARD.md`): what it was trained on and what it started from."""

from __future__ import annotations

from ..config import Config


def stability(cfg: Config) -> list[str]:
    """The options against unstable training, as a section of a card. Only the transformers have them."""
    if cfg.model.name not in ("vit", "primus_m"):
        return []
    s = cfg.stability()
    return ["## Options for stable training", "", f"- Conditioning vector normalized: {'yes' if s['cond_norm'] else 'no'}",
            f"- Limit on shift, scale and gate: {s['mod_limit'] or 'none'}",
            f"- Queries and keys normalized: {'yes' if s['qk_norm'] else 'no'}",
            f"- Gradient norm clipped at: {s['clip_grad']:g}", ""]


def model_card(cfg: Config, info: dict, samples: int) -> str:
    """`info` is what `run.json` records."""
    init = info.get("init")
    size = cfg.model.size if cfg.model.name == "vit" and not cfg.model.dim else cfg.model.name
    lines = [f"# {cfg.run.name}", "",
             f"Encoder `{size}` of [anyzoom](https://github.com/sensein/anyzoom), {info['encoder_params'] / 1e6:.1f} M "
             f"parameters, pretrained without labels on {samples:,} crops.", "",
             *([f"Steps skipped because the gradient was not finite: {info['skipped_steps']}.", ""]
               if info.get("skipped_steps") else []),
             "## Training data", ""]
    for d in cfg.sources.datasets:
        page = f": https://dandiarchive.org/dandiset/{d.dandiset}" if d.dandiset else ""
        lines.append(f"- {d.name} ({d.modality}){page}")
    lines += ["", f"Only assets under these licenses were used: {', '.join(info['allowed_data_licenses'])}. "
              "Specimens listed in `configs/heldout.yaml` were left out.", "", *stability(cfg), "## Initialization", ""]
    if init:
        lines += [init["attribution"], "", f"- Source: {init['url']}, commit `{init['commit']}`, file `{init['file']}`",
                  f"- SHA-256: `{init['sha256']}`", f"- License: {init['license']}",
                  "", "This attribution has to stay with the weights and with everything derived from them."]
    else:
        lines.append("Random. No published weights were used.")
    return "\n".join(lines) + "\n"
