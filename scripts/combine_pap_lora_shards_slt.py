"""
Combine sharded PAP full-erasure (+LoRA) WER runs into one full-test number.

Each shard (eval_wer_xd_lora_slt.py --num_shards N --shard_idx i --skip_baseline)
writes wer_pap_lora_full_shard{i}of{N}.json with {sum_xd, count}. WER is a
macro-average of per-utterance WER, so the full-test value is
    Sigma(sum_xd) / Sigma(count),
identical to a single whole-set run. Clean baseline is taken from the existing
full-test no-LoRA run (same clean system), so we report clean -> defended.

Run (host):  python3 "/raid/home/stek/ssepanta/SLT 2026/src/combine_pap_lora_shards_slt.py"
"""
from __future__ import annotations
import glob
import json
from pathlib import Path

RES = Path("/raid/home/stek/ssepanta/SLT 2026/results")
SHARD_GLOB = str(RES / "wer_pap_lora_full_shard*of*.json")
CLEAN_SRC = RES / "wer_pap_noLoRA_cv_slt.json"   # full-test clean baseline (7.876%)
OUT = RES / "wer_pap_lora_full_cv_slt.json"


def main():
    files = sorted(glob.glob(SHARD_GLOB))
    if not files:
        print(f"[!] no shard files at {SHARD_GLOB}")
        return
    tot_sum, tot_cnt, shards = 0.0, 0, []
    for f in files:
        d = json.load(open(f))
        tot_sum += d["sum_xd"]; tot_cnt += d["count"]
        shards.append({"file": Path(f).name, "count": d["count"],
                       "wer_xd": d["wer"]["xd"], "shard": d.get("shard")})
    wer_xd = tot_sum / tot_cnt
    clean = json.load(open(CLEAN_SRC))["wer"]["baseline_meusli_prompt"]
    out = {
        "setting": "PAP full-erasure (r=70) + co-trained LoRA, full CV test",
        "n_shards": len(files),
        "count": tot_cnt,
        "clean_wer": clean,
        "pap_lora_wer": wer_xd,
        "delta_pp": (wer_xd - clean) * 100,
        "shards": shards,
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(f"[Done] {tot_cnt} utts over {len(files)} shards")
    print(f"  clean      = {clean*100:.2f}%")
    print(f"  PAP+LoRA   = {wer_xd*100:.2f}%  (Δ {(wer_xd-clean)*100:+.2f} pp)")
    print(f"  -> {OUT}")


if __name__ == "__main__":
    main()
