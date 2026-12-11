# vendor/

Code that the scripts import, bundled so that a fresh clone needs no other
repository. `scripts/slt_config.py` adds this folder to `sys.path` (`VENDOR`).

| Path | What it is | Origin | License |
|---|---|---|---|
| `slam_llm/` | the `slam_llm` package (model setup, decoding) | the authors' copy of [X-LANCE/SLAM-LLM](https://github.com/X-LANCE/SLAM-LLM), `src/slam_llm`, with local changes (unchanged since April 2026; the copy the published runs used) | MIT, see `slam_llm/LICENSE` |
| `stage_sam_control.py`, `sam_privacy_core.py`, `slam_stage_extractor.py` | SAM defense, stage extraction | the authors' SLAM-LLM copy, `examples/sam_privacy/` | Apache-2.0 (this repository) |
| `whisper_anon/` | Whisper + MEUSLI feature extraction and related modules | the authors' VoicePrivacy 2026 code | Apache-2.0 (this repository) |

`slam_llm/` differs from upstream X-LANCE/SLAM-LLM commit `a68e78f` (the
wheel listed in `requirements_frozen.txt`): 8 files are changed and 2 upstream
files are absent. The scripts load this
bundled copy, not the wheel.

Some `slam_llm` submodules (AV-HuBERT, CLAP, VALL-E, MusicFM and others) need
extra packages that are not in `requirements.txt`. The scripts in this
repository do not use them.
