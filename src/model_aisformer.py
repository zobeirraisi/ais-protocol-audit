"""Reimplementation of AISFormer (Yu et al., Ocean Engineering 2025) for the comparator study.

REIMPLEMENTATION FIDELITY. The source article is paywalled and no reference
implementation is public, so this file is built from the published description
(title, abstract, highlights) plus standard practice for each named component.
What the source specifies, and what is reconstructed here, is stated
component-by-component so the reader can judge the comparison:

  SPECIFIED  A sparse, high-dimensional four-hot encoding of AIS observations
             that formulates trajectory forecasting as a multi-head
             classification problem over discretized spatial and kinematic
             states. This is the TrAISformer representation, so we reuse
             `model_traisformer.FourHotCodec` verbatim; the two comparators
             therefore consume byte-identical inputs.
  SPECIFIED  A frequency-aware Transformer that integrates spectral
             decomposition into the attention mechanism, so that low-frequency
             cruising behaviour and high-frequency manoeuvring transitions are
             modelled separately over long sequences.
  RECONSTRUCTED  The exact form of the spectral operator, the number and
             placement of retained frequency modes, the decomposition kernel,
             and every training hyper-parameter. See `FrequencyAwareBlock`.

Because the representation, the loss, the decoder and the training budget are
all held identical to `model_traisformer.TrAISformer`, this comparator differs
from that one in exactly one respect -- the attention mechanism -- which is what
makes the pair informative even under reconstruction uncertainty.

Design of the spectral operator. FEDformer-style frequency-enhanced blocks take
the DFT of the *whole* sequence, which is not usable here: the model is trained
with next-step cross-entropy at every position, so any operator that reads
future positions leaks the target. The block implemented here is the causal
analogue. For a fixed period P (the model's maximum sequence length, so the
basis does not change between teacher forcing and autoregressive rollout) and a
selected mode set M, the running spectrum of the prefix is

    X_m(t) = (1/t) * sum_{s<=t} x_s * exp(-2*pi*i*m*s/P).

Retained modes are given a learned complex channel-wise gain and mapped back to
the time domain at position t. The result at t depends only on x_{1..t}, so
causality holds exactly (tested numerically), while the mode set still spans the
spectrum: the lowest modes carry the cruise component and the high modes the
manoeuvre component, which is the separation the source describes.

`CausalFourierMix.kernel` evaluates that definition in its collapsed form -- a
learned causal filter over lags -- rather than by accumulating the spectrum
position by position. The two are the same arithmetic; the collapsed form is
what makes an autoregressive rollout at evaluation batch size affordable.

Mode selection is deterministic (lowest half of the budget, then evenly spaced
across the remainder) rather than the random selection FEDformer uses, so that
the comparator is reproducible across seeds.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_traisformer import EMBED_DIMS, CausalSelfAttention, decode_step, four_hot_loss


def select_modes(period, n_modes):
    """Mode indices spanning the spectrum: lowest half, then evenly spaced high.

    Frequencies above period//2 are redundant for a real signal, so the pool is
    0 .. period//2.
    """
    hi = period // 2
    n_modes = min(n_modes, hi + 1)
    n_low = max(1, n_modes // 2)
    low = list(range(n_low))
    rest = np.linspace(n_low, hi, n_modes - n_low, dtype=int).tolist() if n_modes > n_low else []
    return sorted(dict.fromkeys(low + rest))


class CausalSeriesDecomp(nn.Module):
    """Autoformer's series decomposition made causal: left-padded moving average.

    Returns (seasonal, trend). The trend is the low-pass component -- steady
    cruising -- and the seasonal residual carries the manoeuvre transitions.
    """

    def __init__(self, kernel):
        super().__init__()
        self.kernel = kernel

    def forward(self, x):                                   # x: [B, T, D]
        pad = x[:, :1].expand(-1, self.kernel - 1, -1)
        trend = F.avg_pool1d(torch.cat([pad, x], dim=1).transpose(1, 2),
                             kernel_size=self.kernel, stride=1).transpose(1, 2)
        return x - trend, trend


class CausalFourierMix(nn.Module):
    """Learned complex gain on the running prefix spectrum (see module docstring).

    The spectral operator runs on a `d_freq`-wide projection of the residual
    stream rather than on the full model width, which is FEDformer's own
    arrangement and keeps the added parameter count small enough that the
    capacity comparison against TrAISformer stays meaningful.
    """

    def __init__(self, d_model, period, n_modes, d_freq=96):
        super().__init__()
        self.period = period
        d_freq = min(d_freq, d_model)
        modes = select_modes(period, n_modes)
        self.n_modes = len(modes)
        # cos/sin of the retained modes over the full period: constant, so
        # precomputed once and sliced to the current sequence length.
        t = torch.arange(period, dtype=torch.float32)
        ang = 2 * torch.pi * torch.tensor(modes, dtype=torch.float32)[:, None] * t[None, :] / period
        self.register_buffer("cos", torch.cos(ang))         # [M, P]
        self.register_buffer("sin", torch.sin(ang))
        self.register_buffer("inv_count", 1.0 / torch.arange(1, period + 1, dtype=torch.float32))
        self.down = nn.Linear(d_model, d_freq)
        # Channel-wise complex gain per retained mode. A dense [M, d, d] operator
        # would add millions of parameters per block and make the capacity
        # comparison against TrAISformer meaningless, so the gain is diagonal in
        # channels and cross-channel mixing is left to the projections.
        scale = 1.0 / d_freq ** 0.5
        self.gain_re = nn.Parameter(torch.randn(self.n_modes, d_freq) * scale)
        self.gain_im = nn.Parameter(torch.randn(self.n_modes, d_freq) * scale)
        self.up = nn.Linear(d_freq, d_model)

    def kernel(self, T, dtype):
        """The operator as a causal depthwise filter -> [T, T, d].

        Writing the running spectrum out and collapsing the mode sum,

            y_t = (1/(t+1)) sum_{s<=t} z_s * sum_m [ gr_m cos(w_m (t-s))
                                                     - gi_m sin(w_m (t-s)) ],

        because z is real, so it factors out of the complex product, and the
        phase difference depends only on the lag t - s. The bracket is therefore
        a learned filter over lags, not a per-position quantity: identical
        arithmetic to the prefix-spectrum form, but O(T^2 d) parameters-only work
        instead of an O(B M T d) intermediate, which is what makes the
        autoregressive rollout affordable.
        """
        cos, sin = self.cos[:, :T].to(dtype), self.sin[:, :T].to(dtype)
        # c[lag, d]: the mode sum evaluated at every lag.
        c = (self.gain_re.to(dtype).T @ cos - self.gain_im.to(dtype).T @ sin).T
        t = torch.arange(T, device=cos.device)
        lag = (t[:, None] - t[None, :]).clamp(min=0)        # [T, T]
        k = c[lag]                                          # [T, T, d]
        causal = (t[:, None] >= t[None, :]).to(dtype)
        return k * (causal * self.inv_count[:T, None].to(dtype))[..., None]

    def forward(self, x):                                   # [B, T, D]
        z = self.down(x)
        k = self.kernel(x.shape[1], z.dtype)
        return self.up(torch.einsum("tsd,bsd->btd", k, z))


class FrequencyAwareBlock(nn.Module):
    """Causal self-attention and a causal spectral branch over a decomposed series.

    The trend path is a learned low-pass route (cruise), the attention and
    spectral paths act on the seasonal residual (manoeuvre).
    """

    def __init__(self, d_model, n_heads, dropout, period, n_modes, decomp_kernel,
                 d_freq=96):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.decomp = CausalSeriesDecomp(decomp_kernel)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.freq = CausalFourierMix(d_model, period, n_modes, d_freq)
        self.trend_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))

    def forward(self, x):
        seasonal, trend = self.decomp(self.ln1(x))
        x = x + self.drop(self.attn(seasonal) + self.freq(seasonal)
                          + self.trend_proj(trend))
        return x + self.mlp(self.ln2(x))


class AISFormer(nn.Module):
    """Four-hot classification forecaster with frequency-aware attention.

    Interface is identical to `model_traisformer.TrAISformer` (`forward`, `loss`,
    `rollout`) so both comparators run through the same trainer, the same
    decoding protocols and the same evaluation code.
    """

    def __init__(self, n_bins, max_len=36, n_layers=8, n_heads=8, dropout=0.1,
                 embed_dims=EMBED_DIMS, n_modes=16, decomp_kernel=5, d_freq=96,
                 blur_n=0, blur_w=1.0, top_k=None, r_vicinity=None):
        super().__init__()
        # Loss and decoder are shared with TrAISformer (same helpers, same flags)
        # so that the pair differs in the attention mechanism alone.
        self.blur_n, self.blur_w = blur_n, blur_w
        self.top_k, self.r_vicinity = top_k, r_vicinity
        self.n_bins = tuple(n_bins)
        d_model = sum(embed_dims)
        self.d_model = d_model
        self.attr_emb = nn.ModuleList([nn.Embedding(n, d)
                                       for n, d in zip(n_bins, embed_dims)])
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            FrequencyAwareBlock(d_model, n_heads, dropout, max_len, n_modes,
                                decomp_kernel, d_freq)
            for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, n) for n in n_bins])
        self.apply(self._init)
        nn.init.normal_(self.pos_emb, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, idx, side=None):
        # `side` is accepted and ignored: only GATransformer, whose spatial stage
        # reads surrounding traffic, consumes it. See `train_traisformer.py`.
        B, T, _ = idx.shape
        h = torch.cat([emb(idx[:, :, k]) for k, emb in enumerate(self.attr_emb)], dim=-1)
        h = self.drop(h + self.pos_emb[:, :T])
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        return [head(h) for head in self.heads]

    def loss(self, idx, side=None):
        logits = self(idx[:, :-1])
        return four_hot_loss(logits, idx[:, 1:], self.blur_n, self.blur_w)

    @torch.no_grad()
    def rollout(self, ctx, n_steps, mode="sample", temperature=1.0, side=None):
        seq = ctx
        out = []
        for _ in range(n_steps):
            logits = self(seq[:, -self.pos_emb.size(1):])
            nxt = decode_step([lg[:, -1] for lg in logits], seq[:, -1], mode,
                              temperature, self.top_k, self.r_vicinity)[:, None, :]
            out.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        return torch.cat(out, dim=1)
