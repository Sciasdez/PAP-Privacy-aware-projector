"""Check every number printed in the paper against the shipped result files.

This answers the question "does this repo actually contain the paper's numbers?"
It does NOT re-run the experiments (see reproduce_tier1.sh for that) -- it checks
the reference JSONs in results/ against the values as typeset in the paper, so
any transcription error between experiment output and manuscript is caught.

Usage:
    python3 verify_paper_numbers.py                # check shipped results/
    python3 verify_paper_numbers.py --dir OTHERDIR # check a fresh reproduction

Exit code 0 = every number matches within tolerance.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Values as typeset in the accepted paper. pp = percentage points.
# tol: accuracies are quoted to 1 decimal, so 0.05pp covers rounding.
TOL_PP = 0.05
TOL_SMSR = 0.005

FAILS: list[str] = []
CHECKS = 0


def load(d: Path, name: str):
    p = d / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def chk(label: str, got, want, tol, unit=""):
    global CHECKS
    CHECKS += 1
    if got is None:
        FAILS.append(f"{label}: MISSING source value (want {want})")
        print(f"  MISS  {label:52s} want {want}{unit}")
        return
    ok = abs(got - want) <= tol
    if not ok:
        FAILS.append(f"{label}: got {got}, paper says {want}")
    print(f"  {'ok  ' if ok else 'FAIL'}  {label:52s} got {got:.4f}{unit}  paper {want}{unit}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="results dir (default: <repo>/results)")
    args = ap.parse_args()
    d = Path(args.dir) if args.dir else Path(__file__).resolve().parent.parent / "results"
    print(f"checking against: {d}\n")

    # ── Table III: CV mitigation, adaptive probe ────────────────────────────
    print("TABLE III  (CV, speaker-ID target, adaptive probe pi^(1))")
    mlp = load(d, "mlp_probe_compare_cv_slt.json")
    sam = load(d, "sam_cv_slt.json")
    pap = load(d, "xd_probe_leace_slt.json")

    if mlp:
        r = mlp["results"]
        chk("III clean speaker", r["clean"]["linear"]["spk"] * 100, 75.4, TOL_PP, "%")
        chk("III clean gender", r["clean"]["linear"]["gender"] * 100, 92.6, TOL_PP, "%")
        chk("III clean age", r["clean"]["linear"]["age"] * 100, 82.7, TOL_PP, "%")
        chk("III clean accent", r["clean"]["linear"]["accent"] * 100, 88.2, TOL_PP, "%")
        chk("III FamilyC speaker", r["family_c"]["linear"]["spk"] * 100, 54.6, TOL_PP, "%")
        chk("III FamilyC gender", r["family_c"]["linear"]["gender"] * 100, 82.6, TOL_PP, "%")
        chk("III FamilyC age", r["family_c"]["linear"]["age"] * 100, 67.3, TOL_PP, "%")
        chk("III FamilyC accent", r["family_c"]["linear"]["accent"] * 100, 64.6, TOL_PP, "%")
        chk("III FamilyC SMSR", r["family_c"]["linear"]["smsr_adapt"], 0.14, TOL_SMSR)
        chk("III PAP SMSR", r["pap"]["linear"]["smsr_adapt"], 0.35, TOL_SMSR)
    if pap:
        c = pap["cv"]["probe_acc"]
        chk("III PAP speaker", c["spk"] * 100, 5.5, TOL_PP, "%")
        chk("III PAP gender", c["gender"] * 100, 77.8, TOL_PP, "%")
        chk("III PAP age", c["age"] * 100, 63.3, TOL_PP, "%")
        chk("III PAP accent", c["accent"] * 100, 53.1, TOL_PP, "%")

    # WER columns (full CV test, 46,421 utts)
    for fn, label, want in [
        ("wer_familyc_k20_noLoRA_cv_slt.json", "III FamilyC WER no-refit", 9.7),
        ("wer_familyc_k20_lora_cv_slt.json", "III FamilyC WER +LoRA", 9.1),
        ("wer_pap_noLoRA_cv_slt.json", "III PAP WER no-refit", 9.6),
    ]:
        j = load(d, fn)
        chk(label, j["wer"]["xd"] * 100 if j else None, want, TOL_PP, "%")
    j = load(d, "wer_pap_lora_full_cv_slt.json")
    chk("III PAP WER +LoRA", j["pap_lora_wer"] * 100 if j else None, 9.3, TOL_PP, "%")
    chk("III clean WER (full test)", j["clean_wer"] * 100 if j else None, 7.9, TOL_PP, "%")
    chk("III full-test utt count", j["count"] if j else None, 46421, 0)

    if sam:
        # The SAM row quotes the ADAPTIVE probe. Adaptive speaker accuracy is
        # stored as its complement (target_flip_rate): acc = 1 - flip.
        a = sam["adaptive_smsr"]
        chk("III SAM speaker (adaptive)", (1 - a["target_flip_rate"]) * 100, 98.7, TOL_PP, "%")
        chk("III SAM gender", a["per_nontarget"]["gender"] * 100, 92.3, TOL_PP, "%")
        chk("III SAM age", a["per_nontarget"]["age_group"] * 100, 85.7, TOL_PP, "%")
        chk("III SAM accent", a["per_nontarget"]["accent"] * 100, 90.8, TOL_PP, "%")
        chk("III SAM SMSR", a["joint"], 0.004, TOL_SMSR)
        chk("III SAM WER clean", sam["wer"]["clean"] * 100, 7.7, TOL_PP, "%")
        chk("III SAM WER defended", sam["wer"]["defended"] * 100, 7.9, TOL_PP, "%")
        # the paper's "fixed probe drives speaker to 0.0%" claim
        chk("III SAM fixed-probe speaker", sam["probe_acc"]["speaker_id"]["defended"] * 100,
            0.0, TOL_PP, "%")

    # ── Table IV: nonlinear attacker ────────────────────────────────────────
    print("\nTABLE IV  (linear vs two-layer MLP probe)")
    if mlp:
        r = mlp["results"]
        chk("IV CV clean MLP", r["clean"]["mlp"]["spk"] * 100, 72.2, TOL_PP, "%")
        chk("IV CV FamilyC MLP", r["family_c"]["mlp"]["spk"] * 100, 47.4, TOL_PP, "%")
        chk("IV CV PAP MLP", r["pap"]["mlp"]["spk"] * 100, 14.9, TOL_PP, "%")
        chk("IV CV FamilyC SMSR mlp", r["family_c"]["mlp"]["smsr_adapt"], 0.19, TOL_SMSR)
        chk("IV CV PAP SMSR mlp", r["pap"]["mlp"]["smsr_adapt"], 0.26, TOL_SMSR)
    rst = load(d, "mlp_probe_compare_rst_indomain_slt.json")
    if rst:
        r = rst["results"]
        chk("IV RST clean linear", r["clean"]["linear"]["emotion"] * 100, 93.0, TOL_PP, "%")
        chk("IV RST clean MLP", r["clean"]["mlp"]["emotion"] * 100, 93.8, TOL_PP, "%")
        chk("IV RST FamilyC linear", r["family_c_k6"]["linear"]["emotion"] * 100, 15.3, TOL_PP, "%")
        chk("IV RST FamilyC MLP", r["family_c_k6"]["mlp"]["emotion"] * 100, 92.7, TOL_PP, "%")
        chk("IV RST PAP linear", r["pap_leace"]["linear"]["emotion"] * 100, 15.3, TOL_PP, "%")
        chk("IV RST PAP MLP", r["pap_leace"]["mlp"]["emotion"] * 100, 93.5, TOL_PP, "%")
        chk("IV RST FamilyC SMSR lin", r["family_c_k6"]["linear"]["smsr"], 0.82, TOL_SMSR)
        chk("IV RST FamilyC SMSR mlp", r["family_c_k6"]["mlp"]["smsr"], 0.06, TOL_SMSR)
        chk("IV RST PAP SMSR lin", r["pap_leace"]["linear"]["smsr"], 0.82, TOL_SMSR)
        chk("IV RST PAP SMSR mlp", r["pap_leace"]["mlp"]["smsr"], 0.06, TOL_SMSR)

    # ── Table V: RST emotion ────────────────────────────────────────────────
    print("\nTABLE V  (in-domain RST, emotion target)")
    ad = load(d, "adaptive_smsr_rst_indomain_slt.json")
    if ad:
        r = ad["results"]
        chk("V clean emotion", r["clean"]["probe_acc_on_defended_z"]["emotion"] * 100, 93.0, TOL_PP, "%")
        chk("V clean gender", r["clean"]["probe_acc_on_defended_z"]["gender"] * 100, 99.9, TOL_PP, "%")
        chk("V clean speaker", r["clean"]["probe_acc_on_defended_z"]["speaker_id"] * 100, 96.1, TOL_PP, "%")
        fc, pp = r["family_c_k6"], r["pap_leace"]
        chk("V FamilyC emotion", fc["probe_acc_on_defended_z"]["emotion"] * 100, 15.3, TOL_PP, "%")
        chk("V FamilyC gender", fc["probe_acc_on_defended_z"]["gender"] * 100, 100.0, TOL_PP, "%")
        chk("V FamilyC speaker", fc["probe_acc_on_defended_z"]["speaker_id"] * 100, 96.5, TOL_PP, "%")
        chk("V FamilyC SMSR", fc["adaptive_smsr"]["joint"], 0.819, TOL_SMSR)
        chk("V PAP emotion", pp["probe_acc_on_defended_z"]["emotion"] * 100, 15.3, TOL_PP, "%")
        chk("V PAP gender", pp["probe_acc_on_defended_z"]["gender"] * 100, 99.9, TOL_PP, "%")
        chk("V PAP speaker", pp["probe_acc_on_defended_z"]["speaker_id"] * 100, 96.8, TOL_PP, "%")
        chk("V PAP SMSR", pp["adaptive_smsr"]["joint"], 0.819, TOL_SMSR)
    sr = load(d, "sam_rst_indomain_slt.json")
    if sr:
        a = sr["results"]["adaptive"]
        chk("V SAM emotion (adaptive)", a["emotion"] * 100, 100.0, TOL_PP, "%")
        chk("V SAM gender", a["gender"] * 100, 99.9, TOL_PP, "%")
        chk("V SAM speaker", a["speaker_id"] * 100, 96.0, TOL_PP, "%")
        chk("V SAM SMSR", a["smsr"], 0.000, TOL_SMSR)
        chk("V SAM fixed-probe emotion", sr["results"]["fixed"]["emotion"] * 100, 0.0, TOL_PP, "%")

    w = load(d, "wer_rst_indomain_slt.json")
    if w:
        chk("V clean WER", w["wer"]["clean"] * 100, 25.1, TOL_PP, "%")
        chk("V SAM WER", w["wer"]["sam"] * 100, 24.9, TOL_PP, "%")
        chk("V FamilyC WER", w["wer"]["family_c"] * 100, 43.8, TOL_PP, "%")
        chk("V PAP WER", w["wer"]["pap"] * 100, 21.7, TOL_PP, "%")
        chk("V FamilyC dWER", w["delta_vs_clean"]["family_c"] * 100, 18.7, TOL_PP, "pp")
        chk("V PAP dWER", w["delta_vs_clean"]["pap"] * 100, -3.4, TOL_PP, "pp")

    # ── Figure 2a source data ───────────────────────────────────────────────
    print("\nFIGURE 2a  (suppression-depth curve endpoints)")
    sw = load(d, "leace_privacy_sweep_cv_slt.json")
    if sw:
        curve = {c["rank"]: c for c in sw["curve"]}
        chk("Fig2a PAP r=0 (clean)", curve[0]["spk"] * 100, 75.4, TOL_PP, "%")
        chk("Fig2a PAP r=4", curve[4]["spk"] * 100, 55.4, TOL_PP, "%")
        chk("Fig2a chance floor", sw["chance"] * 100, 1.4, TOL_PP, "%")
        # in-text matched-suppression comparison (r=4 vs Family C K=20)
        chk("in-text r=4 accent", curve[4]["accent"] * 100, 73.1, TOL_PP, "%")
        chk("in-text r=4 age", curve[4]["age"] * 100, 78.8, TOL_PP, "%")
        chk("in-text r=4 gender", curve[4]["gender"] * 100, 86.1, TOL_PP, "%")

    print("\n" + "=" * 72)
    print(f"{CHECKS - len(FAILS)}/{CHECKS} checks passed")
    if FAILS:
        print(f"\n{len(FAILS)} MISMATCH(ES):")
        for f in FAILS:
            print("  -", f)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
