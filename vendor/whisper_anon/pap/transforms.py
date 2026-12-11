"""
Signal transformation for PAP training: random formant + pitch scaling.

Following Fong (SpeechTek 2022) / Matassoni, Fong, Brutti (Applied Sciences 2024):
  - formant shift ratio ρ_f ~ U[1/1.4, 1.4]
  - pitch shift ratio   ρ_p ~ U[1/1.5, 1.5]

Applied to the raw waveform before Whisper encoding, so the encoder sees
same words / different speaker characteristics for the cosine invariance loss.
"""

from __future__ import annotations

import numpy as np

try:
    import parselmouth
    from parselmouth.praat import call as _praat_call
    _HAS_PARSELMOUTH = True
except ImportError:
    _HAS_PARSELMOUTH = False


class SignalTransform:
    """
    Random formant + pitch scaling via Praat (parselmouth).

    Args:
        formant_low/high : bounds for formant shift ratio  (default: [1/1.4, 1.4])
        pitch_low/high   : bounds for pitch shift ratio    (default: [1/1.5, 1.5])
        seed             : optional fixed seed (None → different per call)
    """

    def __init__(
        self,
        formant_low:  float = 1.0 / 1.4,
        formant_high: float = 1.4,
        pitch_low:    float = 1.0 / 1.5,
        pitch_high:   float = 1.5,
        seed: int | None = None,
    ) -> None:
        self.formant_low  = formant_low
        self.formant_high = formant_high
        self.pitch_low    = pitch_low
        self.pitch_high   = pitch_high
        self._rng = np.random.default_rng(seed)

        if not _HAS_PARSELMOUTH:
            import warnings
            warnings.warn(
                "praat-parselmouth not installed. Run: pip install praat-parselmouth. "
                "Falling back to pitch-only torchaudio transform.",
                ImportWarning, stacklevel=2,
            )

    def __call__(self, wav: np.ndarray, sr: int = 16_000) -> np.ndarray:
        """
        Apply random formant + pitch scaling.

        Args:
            wav : (L,) float32 waveform in [-1, 1]
            sr  : sample rate
        Returns:
            wav_tilde : (L,) float32, same length ±1 sample (padded/trimmed)
        """
        rho_f = float(self._rng.uniform(self.formant_low,  self.formant_high))
        rho_p = float(self._rng.uniform(self.pitch_low,    self.pitch_high))

        if _HAS_PARSELMOUTH:
            out = self._praat_with_timeout(wav, sr, rho_f, rho_p, timeout=5.0)
        else:
            out = self._fallback_transform(wav, sr, rho_p)

        # Ensure exact same length
        L = len(wav)
        if len(out) < L:
            out = np.pad(out, (0, L - len(out)))
        else:
            out = out[:L]
        return out.astype(np.float32)

    # ------------------------------------------------------------------

    def _praat_with_timeout(
        self, wav: np.ndarray, sr: int, rho_f: float, rho_p: float,
        timeout: float = 5.0,
    ) -> np.ndarray:
        """Run _praat_transform in a daemon thread; fall back to original if it hangs."""
        import threading
        result: list = [None]

        def _target():
            try:
                result[0] = self._praat_transform(wav, sr, rho_f, rho_p)
            except Exception:
                pass  # PraatError or any other failure → leave result[0] as None

        t = threading.Thread(target=_target, daemon=True)
        t.start()
        t.join(timeout=timeout)
        # If Praat finished in time, use its output; otherwise return original.
        return result[0] if result[0] is not None else wav.copy()

    def _praat_transform(
        self, wav: np.ndarray, sr: int, rho_f: float, rho_p: float
    ) -> np.ndarray:
        sound  = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=sr)
        result = _praat_call(
            sound, "Change gender",
            75.0,   # minimum pitch (Hz)
            600.0,  # maximum pitch (Hz)
            rho_f,  # formant shift ratio
            0.0,    # new pitch median — 0 = keep original median, apply relative rho_p
            rho_p,  # pitch range factor
            1.0,    # duration factor
        )
        return result.values[0].astype(np.float32)  # (n_samples,)

    def _fallback_transform(
        self, wav: np.ndarray, sr: int, rho_p: float
    ) -> np.ndarray:
        import torch
        t = torch.from_numpy(wav.astype(np.float32)).unsqueeze(0)  # (1, L)
        n_steps = float(12.0 * np.log2(rho_p))
        try:
            import torchaudio.functional as TAF
            t = TAF.pitch_shift(t, sr, n_steps=n_steps)
        except Exception:
            pass  # return unmodified if torchaudio pitch_shift unavailable
        return t.squeeze(0).numpy()


# ---------------------------------------------------------------------------
# PAP v3 — NANSY-style multi-perturbation
# ---------------------------------------------------------------------------

def _formant_shift_librosa(wav: np.ndarray, sr: int, rho_f: float) -> np.ndarray:
    """Formant shift via double-resample (librosa/scipy). No Praat, guaranteed to terminate."""
    from scipy.signal import resample as scipy_resample
    if abs(rho_f - 1.0) <= 0.02:
        return wav.astype(np.float32)
    N = len(wav)
    N_shifted = max(1, int(round(N / rho_f)))
    x = scipy_resample(wav.astype(np.float32), N_shifted)
    return scipy_resample(x, N).astype(np.float32)


def _pitch_shift_librosa(wav: np.ndarray, sr: int, rho_p: float) -> np.ndarray:
    """Pitch shift via librosa phase vocoder. Preserves duration."""
    import librosa
    if abs(rho_p - 1.0) < 0.005:
        return wav.astype(np.float32)
    n_steps = float(12.0 * np.log2(rho_p))
    return librosa.effects.pitch_shift(wav.astype(np.float32), sr=sr, n_steps=n_steps)


def _apply_biquad_peak(wav: np.ndarray, sr: int, f0: float,
                       gain_db: float, Q: float) -> np.ndarray:
    """Robert Bristow-Johnson cookbook: peaking EQ biquad."""
    from scipy.signal import lfilter
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * Q)
    cos_w0 = np.cos(w0)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A

    b = np.array([b0, b1, b2], dtype=np.float64) / a0
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return lfilter(b, a, wav).astype(np.float32)


def parametric_eq(wav: np.ndarray, sr: int = 16000,
                  n_bands: int = 8,
                  freq_range: tuple = (60.0, 7500.0),
                  gain_db_range: tuple = (-12.0, 12.0),
                  q_range: tuple = (0.5, 5.0),
                  rng: "np.random.Generator | None" = None) -> np.ndarray:
    """Apply N peaking EQ biquads in series with random parameters (NANSY-style)."""
    if rng is None:
        rng = np.random.default_rng()
    out = wav.copy().astype(np.float32)
    f_low, f_high = freq_range
    for _ in range(n_bands):
        f0 = float(np.exp(rng.uniform(np.log(f_low), np.log(f_high))))
        gain_db = float(rng.uniform(*gain_db_range))
        Q = float(rng.uniform(*q_range))
        out = _apply_biquad_peak(out, sr, f0, gain_db, Q)
    return out


def breathiness_perturb(wav: np.ndarray, sr: int = 16000,
                         strength_range: tuple = (0.0, 0.15),
                         noise_band: tuple = (1000.0, 7000.0),
                         rng: "np.random.Generator | None" = None) -> np.ndarray:
    """Mix amplitude-modulated band-passed noise into the signal to increase breathiness."""
    if rng is None:
        rng = np.random.default_rng()
    strength = float(rng.uniform(*strength_range))
    if strength < 1e-3:
        return wav.astype(np.float32)

    noise = rng.standard_normal(wav.shape).astype(np.float32)
    from scipy.signal import butter, lfilter
    f_lo, f_hi = noise_band
    nyq = sr / 2
    b, a = butter(4, [f_lo / nyq, f_hi / nyq], btype="band")
    noise = lfilter(b, a, noise).astype(np.float32)

    envelope = np.abs(wav).astype(np.float32)
    win = max(1, int(0.02 * sr))
    kernel = np.ones(win, dtype=np.float32) / win
    envelope_smooth = np.convolve(envelope, kernel, mode="same").astype(np.float32)
    peak = float(envelope_smooth.max() + 1e-8)
    envelope_smooth /= peak

    out = wav + strength * (noise * envelope_smooth)
    max_abs = float(np.abs(out).max() + 1e-8)
    if max_abs > 0.99:
        out *= 0.99 / max_abs
    return out.astype(np.float32)


def additive_noise(wav: np.ndarray, sr: int = 16000,
                    snr_db_range: tuple = (15.0, 40.0),
                    rng: "np.random.Generator | None" = None) -> np.ndarray:
    """Add white Gaussian noise at a random SNR within range."""
    if rng is None:
        rng = np.random.default_rng()
    snr_db = float(rng.uniform(*snr_db_range))

    signal_power = float(np.mean(wav.astype(np.float64) ** 2) + 1e-10)
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = rng.standard_normal(wav.shape).astype(np.float32) * float(np.sqrt(noise_power))

    out = wav + noise
    max_abs = float(np.abs(out).max() + 1e-8)
    if max_abs > 0.99:
        out *= 0.99 / max_abs
    return out.astype(np.float32)


class NansyStyleTransform:
    """NANSY-style multi-perturbation: formant + parametric EQ + breathiness + additive noise.

    NO pitch shift — F0 contour preserved, emotion encoding protected.
    Use as a drop-in replacement for SignalTransform when building PAP v3 cache.
    """

    def __init__(self,
                 use_formant: bool = True,
                 use_pitch: bool = False,
                 use_eq: bool = True,
                 use_breathiness: bool = True,
                 use_noise: bool = True,
                 formant_range: tuple = (1.0 / 1.4, 1.4),
                 pitch_range: tuple = (1.0 / 1.07, 1.07),
                 eq_n_bands: int = 8,
                 breathiness_range: tuple = (0.0, 0.15),
                 noise_snr_db_range: tuple = (15.0, 40.0),
                 seed=None):
        self.use_formant = use_formant
        self.use_pitch = use_pitch
        self.use_eq = use_eq
        self.use_breathiness = use_breathiness
        self.use_noise = use_noise
        self.formant_range = formant_range
        self.pitch_range = pitch_range
        self.eq_n_bands = eq_n_bands
        self.breathiness_range = breathiness_range
        self.noise_snr_db_range = noise_snr_db_range
        if isinstance(seed, np.random.Generator):
            self.rng = seed
        else:
            self.rng = np.random.default_rng(seed)

    def __call__(self, wav: np.ndarray, sr: int = 16000) -> np.ndarray:
        out = wav.astype(np.float32)

        if self.use_formant:
            rho_f = float(self.rng.uniform(*self.formant_range))
            out = _formant_shift_librosa(out, sr, rho_f)

        if self.use_pitch:
            rho_p = float(self.rng.uniform(*self.pitch_range))
            out = _pitch_shift_librosa(out, sr, rho_p)

        if self.use_eq:
            out = parametric_eq(out, sr, n_bands=self.eq_n_bands, rng=self.rng)

        if self.use_breathiness:
            out = breathiness_perturb(out, sr,
                                       strength_range=self.breathiness_range,
                                       rng=self.rng)

        if self.use_noise:
            out = additive_noise(out, sr,
                                  snr_db_range=self.noise_snr_db_range,
                                  rng=self.rng)

        L = len(wav)
        if len(out) > L:
            out = out[:L]
        elif len(out) < L:
            out = np.pad(out, (0, L - len(out)))
        return out
