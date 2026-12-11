"""Central path configuration for the SLT 2026 release.

Every path the scripts need is resolved here, in this order:
  1. an environment variable, if set
  2. a repo-relative default (works out of the box after `git clone`)

So a fresh clone needs no edits for the CPU/probe tier -- the bundled data under
`data/` is found automatically. The GPU/WER tier additionally needs external
corpora and models, which have no repo-relative default; point the
SLT_EUROLLM / SLT_MEUSLI_CKPT variables at your own copies (see README).
"""
from __future__ import annotations

import os
from pathlib import Path

# ── repo layout ──────────────────────────────────────────────────────────────
REPO = Path(os.environ.get("SLT_REPO", Path(__file__).resolve().parent.parent))

DATA = Path(os.environ.get("SLT_DATA", REPO / "data"))
RESULTS = Path(os.environ.get("SLT_RESULTS", REPO / "results"))
CHECKPOINTS = Path(os.environ.get("SLT_CHECKPOINTS", REPO / "checkpoints"))

Z_CACHE = str(DATA / "z_cache")
METADATA = DATA / "metadata"
OUT_DIR = str(RESULTS)

# ── bundled metadata (tier 1: probes / erasers / figures) ────────────────────
# pandas reads .csv.gz transparently; the slim CV file is column-reduced but
# row-identical to the original, verified to yield bit-identical label arrays.
CV_META_CSV = str(METADATA / "privacy_metadata_cv_stage_slim.csv.gz")
RST_META_CSV = os.environ.get("SLT_RST_META",
                              str(METADATA / "privacy_metadata_rst_indomain.csv.gz"))

# Tier-2 only. The slim CV file above drops the columns the probe scripts never
# read (audio_path, transcript, target, key, emotion) to get under GitHub's
# 100 MB file limit -- but the WER/SAM decoding scripts DO read them, so they
# need the original. No repo-relative default: it is not redistributable here.
CV_META_CSV_FULL = os.environ.get(
    "SLT_CV_META_FULL",
    "/workspace/ssepanta/SLAM-LLM/examples/sam_privacy/privacy_metadata_cv_stage.csv",
)
LABEL_ENC = str(METADATA / "label_encoders.json")
SAVEE_MAP_PATH = str(RESULTS / "savee_transcripts.json")

# ── external dependencies (tier 2: WER decoding) ─────────────────────────────
# No repo-relative default: these are large third-party artefacts the user must
# obtain themselves. Values below are the paths used for the published runs.
# slam_llm itself is bundled under vendor/ (see vendor/README.md), so no
# SLAM-LLM checkout is needed. The EuroLLM weights are not bundled.
LLM_PATH = os.environ.get("SLT_EUROLLM", "/workspace/SLAM-LLM/models/eurollm-1.7b-instruct")
MEUSLI_CKPT = os.environ.get(
    "SLT_MEUSLI_CKPT",
    "/workspace/.cache/huggingface/hub/models--SpeechTek--MEUSLI_projector_v2/"
    "snapshots/5db38c6547f102734db9e4f52fd5f619fd04287d/model.pt",
)
# vendored in-house modules (whisper_anon, stage_sam_control) live here
VENDOR = str(REPO / "vendor")


def check_tier1() -> list[str]:
    """Return a list of missing tier-1 inputs (empty list == ready to run)."""
    missing = []
    for p in (CV_META_CSV, RST_META_CSV, LABEL_ENC):
        if not Path(p).exists():
            missing.append(p)
    for f in ("cv_meusli_v2.npz", "rst_meusli_v2.npz",
              "rst_indomain_test_meusli_v2.npz"):
        if not (Path(Z_CACHE) / f).exists():
            missing.append(str(Path(Z_CACHE) / f))
    return missing


if __name__ == "__main__":
    print(f"REPO        = {REPO}")
    print(f"Z_CACHE     = {Z_CACHE}")
    print(f"CV_META_CSV = {CV_META_CSV}")
    print(f"RST_META_CSV= {RST_META_CSV}")
    print(f"LABEL_ENC   = {LABEL_ENC}")
    print(f"RESULTS     = {RESULTS}")
    print(f"CHECKPOINTS = {CHECKPOINTS}")
    miss = check_tier1()
    print("\ntier-1 inputs:", "ALL PRESENT" if not miss else f"MISSING {len(miss)}")
    for m in miss:
        print("  missing:", m)
