"""
McAdams coefficient speaker anonymization.

Applies per-utterance formant-shifting by modifying LPC pole phases:
    phi_new = phi ^ alpha   (for poles with positive imaginary part)

alpha=1.0 → identity (no shift)
alpha<1.0 → formants shift toward lower frequencies

Reference: Patino et al. 2020, "Speaker anonymisation using the McAdams
coefficient", arXiv 2011.01130. Algorithm matches VPC 2024 baseline B2.
"""

import numpy as np
import scipy.signal as sps


def _modify_poles(poles: np.ndarray, alpha: float) -> np.ndarray:
    new_poles = poles.copy()
    visited = set()
    for i, p in enumerate(poles):
        if i in visited:
            continue
        phi = np.angle(p)
        if not (0 < phi < np.pi):
            continue
        r = np.abs(p)
        phi_new = phi ** alpha
        new_p = r * np.exp(1j * phi_new)
        new_poles[i] = new_p
        # find conjugate partner
        for j, q in enumerate(poles):
            if j != i and j not in visited and np.isclose(q, np.conj(p), atol=1e-8):
                new_poles[j] = np.conj(new_p)
                visited.add(j)
                break
        visited.add(i)
    return new_poles


def mcadams_anonymize(
    audio: np.ndarray,
    sr: int = 16000,
    alpha: float = None,
    alpha_min: float = 0.5,
    alpha_max: float = 0.9,
    lpc_order: int = 20,
    win_ms: float = 25.0,
    hop_ms: float = 12.5,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Apply McAdams formant-shifting to a waveform.

    Args:
        audio:      (T,) float32/float64 waveform, expected range [-1, 1]
        sr:         sample rate (16000)
        alpha:      fixed McAdams coefficient; if None, sample from U(alpha_min, alpha_max)
        alpha_min:  lower bound for random alpha
        alpha_max:  upper bound for random alpha
        lpc_order:  LPC analysis order (20 is standard for 16kHz speech)
        win_ms:     analysis window length in ms
        hop_ms:     frame hop in ms (50% overlap default)
        rng:        numpy Generator for reproducibility

    Returns:
        (T,) float32 anonymized waveform
    """
    if rng is None:
        rng = np.random.default_rng()

    if alpha is None:
        alpha = float(rng.uniform(alpha_min, alpha_max))

    audio = np.asarray(audio, dtype=np.float64)
    T = len(audio)

    win = int(sr * win_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    if win % 2 == 1:
        win += 1  # keep even for symmetric Hann

    # Pre-emphasis
    pre_coef = 0.97
    audio_pe = np.empty_like(audio)
    audio_pe[0] = audio[0]
    audio_pe[1:] = audio[1:] - pre_coef * audio[:-1]

    # Pad so last frame is complete
    n_frames = max(1, 1 + (len(audio_pe) - win) // hop)
    needed = (n_frames - 1) * hop + win
    if needed > len(audio_pe):
        audio_pe = np.pad(audio_pe, (0, needed - len(audio_pe)), mode='constant')

    # Root-Hann window — perfect reconstruction at 50% overlap
    window = np.sqrt(np.hanning(win))

    out = np.zeros(len(audio_pe))
    norm = np.zeros(len(audio_pe))

    for i in range(n_frames):
        s = i * hop
        frame = audio_pe[s:s + win] * window

        # LPC analysis via autocorrelation (Levinson-Durbin via scipy)
        try:
            a = _lpc(frame, lpc_order)
        except (np.linalg.LinAlgError, ValueError):
            # Singular or near-silent frame — pass through
            out[s:s + win] += frame * window
            norm[s:s + win] += window ** 2
            continue

        # Pole modification
        poles = np.roots(a)
        new_poles = _modify_poles(poles, alpha)
        a_new = np.poly(new_poles).real
        # Ensure a_new[0] == 1.0
        if abs(a_new[0]) > 1e-10:
            a_new = a_new / a_new[0]

        # Inverse-filter → residual → re-filter
        residual = sps.lfilter(a, [1.0], frame)
        synth = sps.lfilter([1.0], a_new, residual)

        # Stability guard: reject if synthesis blows up
        if not np.isfinite(synth).all() or np.max(np.abs(synth)) > 10.0:
            synth = frame  # fall back to unmodified frame

        out[s:s + win] += synth * window
        norm[s:s + win] += window ** 2

    # Overlap-add normalisation
    norm[norm < 1e-8] = 1.0
    out = out / norm
    out = out[:T]

    # Undo pre-emphasis (1st-order IIR de-emphasis)
    out_de = sps.lfilter([1.0], [1.0, -pre_coef], out)

    # Clip to valid range
    out_de = np.clip(out_de, -1.0, 1.0)
    return out_de.astype(np.float32)


def _lpc(frame: np.ndarray, order: int) -> np.ndarray:
    """
    LPC via Levinson-Durbin on the autocorrelation sequence.
    Returns coefficient vector a where a[0]=1, shape (order+1,).
    Compatible with np.roots() and scipy.signal.lfilter(a, [1], x).
    """
    # Autocorrelation
    n = len(frame)
    r = np.array([np.dot(frame[:n - k], frame[k:]) for k in range(order + 1)])

    if r[0] < 1e-10:
        raise ValueError("Silent frame")

    # Levinson-Durbin
    a = np.zeros(order + 1)
    a[0] = 1.0
    e = r[0]
    for i in range(1, order + 1):
        lam = -np.dot(a[:i], r[i:0:-1]) / e
        a_new = a.copy()
        for j in range(1, i):
            a_new[j] = a[j] + lam * a[i - j]
        a_new[i] = lam
        a = a_new
        e *= (1.0 - lam ** 2)
        if e <= 0:
            break  # numerical failure — stop early

    return a


class McAdamsAnonymizer:
    """
    Stateful wrapper for use in the inference pipeline.

    Per-utterance alpha is sampled from U(alpha_min, alpha_max).
    Seed the rng for reproducible anonymization of a fixed dataset.
    """

    def __init__(
        self,
        alpha_min: float = 0.5,
        alpha_max: float = 0.9,
        lpc_order: int = 20,
        seed: int = None,
    ):
        assert 0.0 < alpha_min <= alpha_max <= 1.0, \
            f"Need 0 < alpha_min <= alpha_max <= 1, got ({alpha_min}, {alpha_max})"
        assert lpc_order >= 8, f"lpc_order must be >= 8, got {lpc_order}"
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.lpc_order = lpc_order
        self.rng = np.random.default_rng(seed)

    def __call__(self, audio: np.ndarray, sr: int = 16000) -> np.ndarray:
        return mcadams_anonymize(
            audio,
            sr=sr,
            alpha_min=self.alpha_min,
            alpha_max=self.alpha_max,
            lpc_order=self.lpc_order,
            rng=self.rng,
        )
