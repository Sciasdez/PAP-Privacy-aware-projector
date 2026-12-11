import numpy as np
import torch


class F0Anonymizer:
    """
    Mean Reversion F0 + optional AWGN.

    F0_anon = alpha * F0_orig + (1 - alpha) * F0_smoothed + N(0, sigma^2)

    alpha=1.0, sigma=0 → passthrough (no change)
    alpha=0.0          → fully smoothed (most aggressive mean reversion)
    sigma > 0          → Gaussian noise added to voiced frames only

    Unvoiced frames (F0 == 0) always pass through as 0.
    """

    def __init__(self, alpha: float = 0.5, sigma: float = 10.0, n_window: int = 32):
        assert 0.0 <= alpha <= 1.0, f"alpha must be in [0,1], got {alpha}"
        assert sigma >= 0.0, f"sigma must be >= 0, got {sigma}"
        assert n_window > 0, f"n_window must be > 0, got {n_window}"
        self.alpha = alpha
        self.sigma = sigma
        self.n_window = n_window

    @torch.no_grad()
    def __call__(self, f0: torch.Tensor) -> torch.Tensor:
        """
        f0: (T,) tensor of F0 values in Hz; 0 = unvoiced.
        Returns: (T,) tensor with mean-reverted + noise-augmented F0.
        Unvoiced frames are always 0 in the output.
        """
        if self.alpha == 1.0 and self.sigma == 0.0:
            return f0

        device = f0.device
        f0_np = f0.detach().cpu().numpy().astype(np.float64)
        T = len(f0_np)

        voiced_mask = f0_np > 0
        if voiced_mask.sum() < self.n_window:
            # Too few voiced frames to smooth meaningfully — passthrough
            return f0

        # Step 1: interpolate across unvoiced gaps so the moving average
        # doesn't smear voiced regions into zeros.
        voiced_idx = np.where(voiced_mask)[0]
        f0_interp = np.interp(np.arange(T), voiced_idx, f0_np[voiced_idx])

        # Step 2: centered moving average via reflection-padded convolution.
        kernel = np.ones(self.n_window) / self.n_window
        pad = self.n_window // 2
        f0_padded = np.pad(f0_interp, pad, mode="reflect")
        f0_bar = np.convolve(f0_padded, kernel, mode="valid")[:T]

        # Step 3: alpha-mix
        f0_mr = self.alpha * f0_interp + (1.0 - self.alpha) * f0_bar

        # Step 4: AWGN on voiced frames only
        if self.sigma > 0:
            noise = np.random.normal(0.0, self.sigma, size=T)
            f0_mr = f0_mr + noise * voiced_mask.astype(np.float64)

        # Step 5: re-impose unvoiced mask — never introduce F0 in unvoiced regions
        f0_mr = f0_mr * voiced_mask.astype(np.float64)

        # Step 6: clamp to a sane range
        f0_mr = np.clip(f0_mr, 0.0, 600.0)

        return torch.from_numpy(f0_mr.astype(np.float32)).to(device)
