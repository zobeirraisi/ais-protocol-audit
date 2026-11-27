"""Reimplementation of TrAISformer (Nguyen and Fablet) for the comparator study.

Follows the published design rather than adapting it to this paper's encoder:

  - *Sparse four-hot representation.* Each AIS observation (lat, lon, SOG, COG)
    is discretized at 0.01 deg, 0.01 deg, 1 knot and 5 deg respectively; the
    four one-hot vectors are mapped to embeddings of size 256, 256, 128 and 128
    and concatenated into a 768-dimensional observation embedding. Multiplying
    a one-hot vector by an embedding matrix is a table lookup, so the
    concatenated-embedding form implemented here is exactly the published
    "four-hot times embedding matrix" construction.
  - *GPT-style causal transformer*, 8 layers, 8 heads, model width 768, with a
    learned positional embedding over the sequence index -- the index-based
    encoding this paper's positional-encoding ablation takes as its naive
    baseline.
  - *Cross-entropy loss* on each of the four attributes at every next-step
    position, so the model predicts a categorical distribution per attribute
    rather than regressing a coordinate. This is what makes the model
    multimodal, and what the published evaluation exploits.
  - *Stochastic rollout.* Prediction is autoregressive: sample a four-hot
    vector from the four categoricals, map each bin back to its centre, feed
    the result back in. The published protocol draws N = 16 rollouts per test
    trajectory and reports the error of the best one.

Bin counts come from the ROI in `windows_traisformer.CONFIG`, so the
representation is tied to the same region the published model used.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EARTH_RADIUS_KM = 6371.0

# Per-attribute embedding widths, summing to the 768-wide observation embedding.
EMBED_DIMS = (256, 256, 128, 128)


# --------------------------------------------------------------------------
# Published TrAISformer training and decoding details (released code,
# CIA-Oceanix/TrAISformer: models.py `forward`, trainers.py `sample`, and the
# defaults in config_trAISformer.py: blur=True, blur_n=2, blur_loss_w=1.0,
# sample_mode="pos_vicinity", top_k=10, r_vicinity=40). All are opt-in here so
# that results produced before they were added remain reproducible; the
# published-protocol configs switch them on.
# --------------------------------------------------------------------------

def _blur(p):
    """One pass of the released 3-tap uniform smoothing over the bin axis.

    Equal to the released `Conv1d(1, 1, 3, padding=1, padding_mode='replicate')`
    with every weight fixed at 1/3 and no bias.
    """
    k = p.size(-1)
    x = F.pad(p.reshape(-1, 1, k), (1, 1), mode="replicate")
    return F.avg_pool1d(x, kernel_size=3, stride=1).reshape(p.shape)


def four_hot_loss(logits, tgt, blur_n=0, blur_w=1.0):
    """Sum over the four attributes of next-step cross-entropy, plus the
    published multi-resolution ("blur") terms when `blur_n > 0`.

    For each attribute the released code softmaxes the logits, smooths the
    probabilities `blur_n` times, and after every pass adds
    `blur_w * F.nll_loss(smoothed_probs, target)`. It hands *probabilities*,
    not log-probabilities, to `nll_loss`, so each blur term is the negative
    smoothed probability of the true bin (bounded in [-1, 0]) and rewards mass
    placed near the target. That is reproduced as released, not corrected.
    """
    total = 0.0
    for k, lg in enumerate(logits):
        flat = lg.reshape(-1, lg.size(-1)).float()
        t = tgt[:, :, k].reshape(-1)
        loss_k = F.cross_entropy(flat, t)
        if blur_n > 0:
            p = F.softmax(flat, dim=-1)
            for _ in range(blur_n):
                p = _blur(p)
                loss_k = loss_k + blur_w * (-p.gather(1, t[:, None]).mean())
        total = total + loss_k
    return total


def _vicinity_mask(logits, centre, r_vicinity):
    """Released `top_k_nearest_idx`: keep bins within r_vicinity/2 of `centre`."""
    ar = torch.arange(logits.size(-1), device=logits.device)[None, :]
    out = logits.clone()
    out[(ar - centre[:, None]).abs() >= r_vicinity / 2] = -float("inf")
    return out


def _top_k(logits, k):
    """Released `top_k_logits`: keep the k largest logits (ties kept)."""
    v, _ = torch.topk(logits, k)
    out = logits.clone()
    out[out < v[:, [-1]]] = -float("inf")
    return out


def decode_step(logits, last_idx, mode, temperature, top_k=None, r_vicinity=None):
    """One decoding step over the four attribute logits `[B, n_k]` each.

    Order follows the released sampler: temperature, then the position
    vicinity mask on lat/lon around the previous position, then top-k on every
    attribute, then sample (or argmax). With `top_k` and `r_vicinity` both None
    this reduces to the plain temperature-scaled categorical draw.
    """
    step = []
    for k, lg in enumerate(logits):
        lg = lg.float() / temperature
        if r_vicinity is not None and k < 2:
            lg = _vicinity_mask(lg, last_idx[:, k], r_vicinity)
        if top_k is not None:
            lg = _top_k(lg, top_k)
        if mode == "greedy":
            step.append(lg.argmax(dim=-1))
        else:
            step.append(torch.multinomial(F.softmax(lg, dim=-1), 1).squeeze(-1))
    return torch.stack(step, dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop_p = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=2)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.drop_p if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TrAISformer(nn.Module):
    def __init__(self, n_bins, max_len=36, n_layers=8, n_heads=8, dropout=0.1,
                 embed_dims=EMBED_DIMS, blur_n=0, blur_w=1.0, top_k=None,
                 r_vicinity=None):
        """n_bins: (n_lat, n_lon, n_sog, n_cog).

        `blur_n`/`blur_w` enable the released multi-resolution loss and
        `top_k`/`r_vicinity` the released decoder restrictions; all default to
        off (plain cross-entropy, unrestricted categorical draw).
        """
        super().__init__()
        self.blur_n, self.blur_w = blur_n, blur_w
        self.top_k, self.r_vicinity = top_k, r_vicinity
        self.n_bins = tuple(n_bins)
        d_model = sum(embed_dims)
        self.d_model = d_model
        self.attr_emb = nn.ModuleList([nn.Embedding(n, d)
                                       for n, d in zip(n_bins, embed_dims)])
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, dropout)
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
        """idx: [B, T, 4] long bin indices -> list of 4 logit tensors [B, T, n_k].

        `side` is accepted and ignored so that every comparator in
        `train_traisformer.py` presents one interface; only GATransformer, whose
        spatial stage reads surrounding traffic, consumes it.
        """
        B, T, _ = idx.shape
        h = torch.cat([emb(idx[:, :, k]) for k, emb in enumerate(self.attr_emb)], dim=-1)
        h = self.drop(h + self.pos_emb[:, :T])
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        return [head(h) for head in self.heads]

    def loss(self, idx, side=None):
        """Next-step cross-entropy summed over the four attributes."""
        logits = self(idx[:, :-1])
        return four_hot_loss(logits, idx[:, 1:], self.blur_n, self.blur_w)

    @torch.no_grad()
    def rollout(self, ctx, n_steps, mode="sample", temperature=1.0, side=None):
        """Autoregressive rollout from `ctx` [B, T_ctx, 4] -> [B, n_steps, 4] bins.

        mode="sample" draws from the per-attribute categoricals, which is the
        published stochastic decoder; mode="greedy" takes the argmax, giving the
        single deterministic prediction that a one-shot regression model would
        be compared against.
        """
        seq = ctx
        out = []
        for _ in range(n_steps):
            logits = self(seq[:, -self.pos_emb.size(1):])
            nxt = decode_step([lg[:, -1] for lg in logits], seq[:, -1], mode,
                              temperature, self.top_k, self.r_vicinity)[:, None, :]
            out.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        return torch.cat(out, dim=1)


class FourHotCodec:
    """Continuous (lat, lon, SOG, COG) <-> bin indices, and back via bin centres."""

    def __init__(self, cfg):
        roi = cfg["roi"]
        self.lat0, self.lon0 = roi["lat_min"], roi["lon_min"]
        self.dlat, self.dlon = cfg["lat_bin_deg"], cfg["lon_bin_deg"]
        self.dsog, self.dcog = cfg["sog_bin_knots"], cfg["cog_bin_deg"]
        self.n_bins = (cfg["n_lat_bins"], cfg["n_lon_bins"],
                       cfg["n_sog_bins"], cfg["n_cog_bins"])

    def encode(self, seq, anchor=None):
        """seq: [..., 4] float (lat, lon, sog, cog) -> [..., 4] int64 bins.

        `anchor` is accepted and ignored so that this codec and the relative one
        below share an interface; absolute bins do not depend on the window.
        """
        lat = torch.floor((seq[..., 0] - self.lat0) / self.dlat)
        lon = torch.floor((seq[..., 1] - self.lon0) / self.dlon)
        sog = torch.floor(seq[..., 2] / self.dsog)
        cog = torch.floor((seq[..., 3] % 360.0) / self.dcog)
        idx = torch.stack([lat, lon, sog, cog], dim=-1).long()
        for k, n in enumerate(self.n_bins):
            idx[..., k] = idx[..., k].clamp(0, n - 1)
        return idx

    def decode(self, idx, anchor=None):
        """Bin indices -> continuous values at bin centres."""
        lat = self.lat0 + (idx[..., 0].float() + 0.5) * self.dlat
        lon = self.lon0 + (idx[..., 1].float() + 0.5) * self.dlon
        sog = (idx[..., 2].float() + 0.5) * self.dsog
        cog = (idx[..., 3].float() + 0.5) * self.dcog
        return torch.stack([lat, lon, sog, cog], dim=-1)


# Local equirectangular scale, the same constants model_mgformer uses to invert
# its ENU offsets, so every relative representation in the repo agrees.
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320


class RelFourHotCodec:
    """Four-hot codec with position relative to the window anchor (revision R1).

    Identical to FourHotCodec for speed and course. Position is not binned on
    the absolute latitude/longitude grid of the region of interest but as the
    east/north offset in km from the window's anchor (its last context report),
    on a symmetric grid of `bin_km` cells covering +/- `range_km`. The token
    vocabulary therefore says nothing about *where* a vessel is, only how far it
    has moved, so a region never seen in training uses the same tokens as one
    that was. This isolates the position representation: model, loss, decoder,
    vicinity sampler and training are unchanged.

    `anchor` ([..., 2] lat/lon, broadcast over the time axis) is required by
    both encode and decode.
    """

    def __init__(self, cfg, bin_km=0.8, range_km=180.0):
        self.bin_km, self.range_km = float(bin_km), float(range_km)
        self.n_xy = int(round(2 * self.range_km / self.bin_km))
        self.dsog, self.dcog = cfg["sog_bin_knots"], cfg["cog_bin_deg"]
        self.n_bins = (self.n_xy, self.n_xy, cfg["n_sog_bins"], cfg["n_cog_bins"])

    @staticmethod
    def _anchor(anchor, like):
        a = anchor
        while a.dim() < like.dim():          # [B, 2] -> [B, 1, 2] for [B, T, 4]
            a = a.unsqueeze(-2)
        return a[..., 0], a[..., 1]

    def encode(self, seq, anchor):
        lat0, lon0 = self._anchor(anchor, seq)
        north = (seq[..., 0] - lat0) * KM_PER_DEG_LAT
        east = (seq[..., 1] - lon0) * KM_PER_DEG_LON_EQ * torch.cos(torch.deg2rad(lat0))
        x = torch.floor((east + self.range_km) / self.bin_km)
        y = torch.floor((north + self.range_km) / self.bin_km)
        sog = torch.floor(seq[..., 2] / self.dsog)
        cog = torch.floor((seq[..., 3] % 360.0) / self.dcog)
        # Same attribute order as the absolute codec: index 0 is the north
        # (latitude-like) axis and index 1 the east axis, so the vicinity mask
        # and the embedding widths apply exactly as before.
        idx = torch.stack([y, x, sog, cog], dim=-1).long()
        for k, n in enumerate(self.n_bins):
            idx[..., k] = idx[..., k].clamp(0, n - 1)
        return idx

    def decode(self, idx, anchor):
        lat0, lon0 = self._anchor(anchor, idx)
        north = -self.range_km + (idx[..., 0].float() + 0.5) * self.bin_km
        east = -self.range_km + (idx[..., 1].float() + 0.5) * self.bin_km
        lat = lat0 + north / KM_PER_DEG_LAT
        lon = lon0 + east / (KM_PER_DEG_LON_EQ * torch.cos(torch.deg2rad(lat0)))
        sog = (idx[..., 2].float() + 0.5) * self.dsog
        cog = (idx[..., 3].float() + 0.5) * self.dcog
        return torch.stack([lat, lon, sog, cog], dim=-1)


def build_codec(cfg, wcfg):
    """Absolute (published) codec unless the config asks for `position: relative`."""
    if cfg.get("position", "absolute") == "relative":
        return RelFourHotCodec(wcfg, bin_km=cfg.get("rel_bin_km", 0.8),
                               range_km=cfg.get("rel_range_km", 180.0))
    return FourHotCodec(wcfg)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (torch.deg2rad(x) for x in (lat1, lon1, lat2, lon2))
    a = (torch.sin((lat2 - lat1) / 2) ** 2
         + torch.cos(lat1) * torch.cos(lat2) * torch.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(a.clamp(0, 1)))
