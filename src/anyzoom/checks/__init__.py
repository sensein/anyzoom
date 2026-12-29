"""Evaluation harness (issue #16): consistency metrics without ground truth, annotation-based accuracy once human
labels exist, and a JSON + HTML report with a model-card section.

There is no dense ground truth for DANDI 000108, so most of what can be measured is *consistency*:

1. **scale** (``consistency.scale_consistency``): the same physical tissue seen at several pyramid levels (the
   snapshot bank's zoom stacks) should give the same region fractions and objects per unit area or volume;
2. **contrast** (``consistency.contrast_consistency``): monotone intensity maps (gain, gamma, log-contrast) and added
   noise should not change the result;
3. **empty views** (``consistency.empty_behavior``): views with nothing to find (zeros, flat, dark, saturated, and the
   bank's heuristic "empty" stratum) should give no foreground;
4. **reference agreement** (``consistency.reference_agreement``): agreement with reference models (Cellpose, ...) and with the
bank's heuristic tissue strata, always labeled consistency, never accuracy;
5. **accuracy** (``accuracy.accuracy``): imbalance-aware metrics against human or consensus labels only (gold set,
   held-out subject), with cluster-bootstrap CIs and probability cutoffs chosen by nested subject-grouped CV;
   including instance detection (``instances``: one-to-one matching, F1, AP over IoU thresholds, splits, merges),
   boundary error in micrometers (``boundary``: ASSD, HD95, boundary F-score) and ROC-AUC next to PR-AUC (``roc``).

A model is anything that maps a (z, y, x) log(I+1) volume plus its voxel size in um to class probabilities or labels
(``models.EvalModel``); adapters exist for torch modules and training runs, ONNX files (when onnxruntime is
installed) and a few built-in baselines. ``python -m anyzoom.checks run ...`` writes
``report.json``, a self-contained ``report.html`` and ``card-section.md``; ``report.gate_content`` maps a report to the
format of the gate file of sensein/allineate, whose ``scripts/model_gates/report.py`` can gate a trained model.

Only numpy and scipy are needed; torch and onnxruntime are imported lazily by their adapters. See
``docs/checks.md``."""

from __future__ import annotations

SCHEMA = "anyzoom.checks.report"
SCHEMA_VERSION = "1.0.0"
CONSISTENCY_NOTE = (
    "Consistency, not accuracy: these numbers show whether the model behaves the same way under changes "
    "that should not matter (scale, contrast, empty input) or like another pipeline. A model can be "
    "perfectly consistent and consistently wrong."
)
