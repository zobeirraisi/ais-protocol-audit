"""Reimplementation of GATransformer (Yuan et al., Ocean Engineering 326:120902, 2025).

REIMPLEMENTATION FIDELITY. Unlike the AISFormer and MGFormer comparators, this
one is built from the full article, so the architecture, the loss, the decoder
and the feature construction follow the source directly rather than being
reconstructed from an abstract. What is specified and what is ours:

  SPECIFIED  Encoder-decoder over the observation window (source Fig. 1). Two
             parallel encoders: a *spatial* encoder, FFN -> graph attention over
             surrounding vessels -> positional encoding -> multi-head attention;
             and a *temporal* encoder, FFN -> positional encoding -> multi-head
             attention. Their outputs are concatenated and decoded by linear
             layers.
  SPECIFIED  Graph attention exactly as in the source's Eqs. (7)-(9): additive
             attention e_sj = LeakyReLU(a^T [W m_s || W m_j]) over the vessels
             surrounding s, softmax-normalized, multi-head with the heads
             concatenated.
  SPECIFIED  Sinusoidal positional encoding, Eqs. (1)-(2), base 10000.
  SPECIFIED  Direct multi-step decoding: the decoder emits every step of the
             horizon at once. The source ablates the iterative alternative
             ("SSI-Prediction") and finds it worse, so decoding autoregressively
             would be the wrong reading of the method.
  SPECIFIED  Mean squared error on predicted against true positions, Eq. (10),
             described in the text as squared Haversine distance.
  SPECIFIED  Two input feature sets: "4-Fs" (longitude, latitude, SOG, COG) and
             "102-Fs", the same four plus the Haversine distances from the
             vessel to the 98 waterway intersection nodes.
  SPECIFIED  Ablations Without-SE, Without-TE and SSI-Prediction, all three
             reproduced here so our audit can be read against the source's
             Tables 7 and 8.
  RECONSTRUCTED  Neighbour node features are expressed in the target's local
             frame (east/north offset in km, plus SOG and the sine and cosine of
             COG) rather than as absolute coordinates. This is a lossless
             reparameterization of the same information -- the target's own
             position is available to the model -- and is far better conditioned
             than absolute degrees. Because the target and its neighbours then
             carry different raw feature counts, each is embedded by its own FFN
             before the shared graph-attention transform W of Eq. (7).
  RECONSTRUCTED  The neighbourhood definition. The source says "the n vessels
             surrounding vessel s within a certain spatial range" without fixing
             n or the range; we use the eight nearest within 10 km, recorded by
             `neighbors_traisformer.py`.
  RECONSTRUCTED  Layer widths, head counts and FFN depth, swept on validation.

WHAT IS NOT COMPARABLE. The source trains on one month of Ningbo-Zhoushan Port
at a one-minute sampling interval over a region of roughly 1,700 km-squared,
observing 10 or 30 steps and predicting 5 to 60. This paper's corpus is a
ten-minute grid over 46,000 km-squared of Danish water, observing 18 steps and
predicting 18. The step counts are of the same order but the durations are not,
so absolute errors here cannot be read against the source's published metres.
What transfers is the internal comparison: the same model with and without each
of its two claimed components, on identical windows.

LEAKAGE. This is the one comparator whose input reaches outside the trajectory
it predicts, which is why `train_gat.py` runs its neighbour set three ways --
all real traffic, own-split only, and a density-matched control. See that file.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_NBR_FEAT = 5      # matches neighbors_traisformer.N_NBR_FEAT
KM_PER_DEG_LAT = 111.195
SOG_KM_PER_STEP = 1.852 / 6.0        # 1 knot over a 10-minute step


def sinusoidal_pe(n_pos, d_model, device=None):
    """Source Eqs. (1)-(2): PE(t,2i) = sin(t / 10000^(2i/d)), cos for 2i+1."""
    pos = torch.arange(n_pos, dtype=torch.float32, device=device)[:, None]
    i = torch.arange(0, d_model, 2, dtype=torch.float32, device=device)
    denom = torch.pow(10000.0, i / d_model)
    pe = torch.zeros(n_pos, d_model, device=device)
    pe[:, 0::2] = torch.sin(pos / denom)
    pe[:, 1::2] = torch.cos(pos / denom)[:, :pe[:, 1::2].shape[1]]
    return pe


class FFN(nn.Module):
    """The source's dimensionality augmentation: stacked linear layers with ReLU."""

    def __init__(self, d_in, d_out, n_layers=2):
        super().__init__()
        layers, d = [], d_in
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, d_out), nn.ReLU()]
            d = d_out
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GraphAttention(nn.Module):
    """Source Eqs. (7)-(9): multi-head additive attention over surrounding vessels.

    The graph at time step t is the star centred on the target: the node set is
    the target and the vessels within the interaction range, and the edges are
    the target's incident ones, which is what aggregating "the interactions
    between different vessels in the spatial dimension" requires. Heads are
    concatenated, as in Eq. (9).

    The target attends to itself as well as to its neighbours -- the source's
    Fig. 3 draws the self coefficient alpha_ss alongside alpha_s1..alpha_sn --
    so the aggregate is a complete representation of the vessel and its
    surroundings, and a step in open water with no neighbour in range degrades
    to the target's own features rather than to an undefined average.
    """

    def __init__(self, d_model, n_heads, dropout, neg_slope=0.2):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.w = nn.Linear(d_model, d_model, bias=False)      # shared W of Eq. (7)
        self.a_self = nn.Parameter(torch.zeros(n_heads, self.dh))
        self.a_nbr = nn.Parameter(torch.zeros(n_heads, self.dh))
        self.leaky = nn.LeakyReLU(neg_slope)
        self.drop = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.a_self)
        nn.init.xavier_uniform_(self.a_nbr)

    def forward(self, h_self, h_nbr, mask):
        """h_self [B,T,D], h_nbr [B,T,K,D], mask [B,T,K] -> [B,T,D]."""
        B, T, K, _ = h_nbr.shape
        nodes = torch.cat([h_self.unsqueeze(2), h_nbr], dim=2)     # [B,T,K+1,D]
        m = torch.cat([torch.ones_like(mask[..., :1]), mask], dim=2)

        ws = self.w(h_self).view(B, T, self.h, self.dh)
        wn = self.w(nodes).view(B, T, K + 1, self.h, self.dh)
        e = self.leaky((ws.unsqueeze(2) * self.a_self).sum(-1)
                       + (wn * self.a_nbr).sum(-1))                # [B,T,K+1,h]
        e = e.masked_fill(~m.unsqueeze(-1), float("-inf"))
        # The self node is never masked, so no row is all -inf and the softmax
        # is always defined.
        alpha = self.drop(torch.softmax(e, dim=2))
        out = (alpha.unsqueeze(-1) * wn).sum(dim=2).reshape(B, T, self.h * self.dh)
        # sigma of Eq. (8). The source does not name the activation; ELU is the
        # standard choice for an intermediate graph-attention layer.
        return F.elu(out)


class Encoder(nn.Module):
    """Positional encoding followed by stacked multi-head self-attention blocks.

    The attention is unmasked: the model reads the whole observation window at
    once and predicts the horizon in one shot, so there is no future to hide.
    """

    def __init__(self, d_model, n_heads, n_layers, ff, dropout, max_len):
        super().__init__()
        self.register_buffer("pe", sinusoidal_pe(max_len, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=ff, dropout=dropout,
            activation="relu", batch_first=True, norm_first=False)
        self.enc = nn.TransformerEncoder(layer, n_layers)

    def forward(self, x):
        return self.enc(x + self.pe[:x.size(1)])


class GATransformer(nn.Module):
    """Spatial and temporal encoders fused, then decoded to the whole horizon.

    Inputs are the observation window's kinematics, optionally augmented with
    the Haversine distances to the waterway intersection nodes (the source's
    102-Fs). Outputs are east/north offsets in km from the last observed
    position, which is a conditioning choice; the loss and the reported errors
    are both distances on the ground.
    """

    N_KIN = 5       # east, north (km, from window origin), sog, cos cog, sin cog

    def __init__(self, n_pred=18, obs_len=18, intersections=None, d_model=128,
                 n_heads=4, n_layers=2, ff=256, dropout=0.5, ffn_layers=2,
                 gat_heads=4, use_intersections=True, spatial=True, temporal=True,
                 iterative=False):
        super().__init__()
        if not (spatial or temporal):
            raise ValueError("at least one encoder branch must be enabled")
        self.n_pred, self.obs_len = n_pred, obs_len
        self.spatial, self.temporal, self.iterative = spatial, temporal, iterative
        self.use_intersections = use_intersections and intersections is not None
        if self.use_intersections:
            self.register_buffer("nodes", intersections)         # [J,2] lat/lon
        d_in = self.N_KIN + (len(intersections) if self.use_intersections else 0)
        self.d_in = d_in

        if spatial:
            self.ffn_s = FFN(d_in, d_model, ffn_layers)
            self.ffn_n = FFN(N_NBR_FEAT, d_model, ffn_layers)
            self.gat = GraphAttention(d_model, gat_heads, dropout)
            self.enc_s = Encoder(d_model, n_heads, n_layers, ff, dropout, obs_len)
        if temporal:
            self.ffn_t = FFN(d_in, d_model, ffn_layers)
            self.enc_t = Encoder(d_model, n_heads, n_layers, ff, dropout, obs_len)

        d_cat = d_model * (int(spatial) + int(temporal))
        n_out = 1 if iterative else n_pred
        self.decoder = nn.Sequential(
            nn.Linear(d_cat * obs_len, ff), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(ff, n_out * 2))

    def features(self, ctx_km, ctx_kin, ctx_latlon):
        """Assemble the input feature vector: 4-Fs, or 102-Fs with the distances."""
        x = torch.cat([ctx_km, ctx_kin], dim=-1)                 # [B,T,5]
        if not self.use_intersections:
            return x
        lat, lon = ctx_latlon[..., 0], ctx_latlon[..., 1]
        km_lon = KM_PER_DEG_LAT * torch.cos(torch.deg2rad(lat))
        dlat = (lat.unsqueeze(-1) - self.nodes[:, 0]) * KM_PER_DEG_LAT
        dlon = (lon.unsqueeze(-1) - self.nodes[:, 1]) * km_lon.unsqueeze(-1)
        d = torch.sqrt(dlat ** 2 + dlon ** 2 + 1e-6) / 100.0     # [B,T,J], scaled
        return torch.cat([x, d], dim=-1)

    def encode(self, x, nbr, mask):
        parts = []
        if self.spatial:
            # Source Fig. 1: FFN -> graph attention -> positional encoding ->
            # multi-head attention. The graph-attention output carries the branch
            # forward; it already contains the target through its self coefficient.
            h = self.gat(self.ffn_s(x), self.ffn_n(nbr), mask)
            parts.append(self.enc_s(h))
        if self.temporal:
            parts.append(self.enc_t(self.ffn_t(x)))
        return torch.cat(parts, dim=-1)

    def forward(self, ctx_km, ctx_kin, ctx_latlon, nbr, mask, teacher=None):
        """-> [B, n_pred, 2] east/north km offsets from the last observed position.

        With `iterative=True` the decoder emits one step at a time and that step
        is appended to the history for the next one, which is the source's
        SSI-Prediction ablation: "the decoder module outputting only one time
        step of future trajectory points at a time, which are then aggregated
        with historical time steps to collectively participate in predicting the
        next time step".

        `teacher` is the ground-truth future, in the same frame as the output.
        When given, the true step rather than the predicted one is appended, so
        training conditions each step on a correct history. The source does not
        state how it trains this variant, and this is the standard choice: the
        degradation it reports is error accumulation at inference, which a free
        rollout at evaluation reproduces, whereas rolling out freely during
        training as well would fold optimisation failure into the same number.
        Pass no teacher to roll out freely, which is what evaluation does.
        """
        if not self.iterative:
            x = self.features(ctx_km, ctx_kin, ctx_latlon)
            h = self.encode(x, nbr, mask).flatten(1)
            return self.decoder(h).view(-1, self.n_pred, 2)

        km, kin, ll = ctx_km, ctx_kin, ctx_latlon
        out = []
        for t in range(self.n_pred):
            x = self.features(km[:, -self.obs_len:], kin[:, -self.obs_len:],
                              ll[:, -self.obs_len:])
            h = self.encode(x, nbr, mask).flatten(1)
            # One future trajectory *point*, in the same frame as the direct
            # decoder's: an offset from the anchor, not a step-to-step delta.
            step = self.decoder(h).view(-1, 1, 2)                # [B,1,2]
            out.append(step)

            # What gets appended to the history. Detached in either case: the
            # gradient of step t+1 must not run back through the prediction at
            # step t, or the graph is n_pred encoders deep and the derived speed
            # below -- a square root that is not differentiable at zero
            # displacement -- multiplies its gradient along the whole chain.
            nxt = (teacher[:, t:t + 1] if teacher is not None else step).detach()
            d = nxt - km[:, -1:]                                 # one-step delta
            de, dn = d[..., 0], d[..., 1]
            # Speed and course are carried from that delta so the appended step
            # is a complete observation, on the same scale as the observed
            # context: knots over a ten-minute step, divided by ten as in
            # train_gat.build_inputs.
            sog = torch.sqrt(de ** 2 + dn ** 2 + 1e-6) / (SOG_KM_PER_STEP * 10.0)
            cog = torch.atan2(de, dn)
            new_kin = torch.stack([sog, torch.cos(cog), torch.sin(cog)], dim=-1)
            lat = ll[:, -1:, 0] + dn / KM_PER_DEG_LAT
            lon = ll[:, -1:, 1] + de / (KM_PER_DEG_LAT
                                        * torch.cos(torch.deg2rad(ll[:, -1:, 0])))
            km = torch.cat([km, nxt], dim=1)
            kin = torch.cat([kin, new_kin], dim=1)
            ll = torch.cat([ll, torch.stack([lat, lon], dim=-1)], dim=1)
        return torch.cat(out, dim=1)


def test_shapes(device="cpu"):
    """Every configuration builds and produces the right output shape."""
    torch.manual_seed(0)
    B, T, K, P, J = 3, 18, 8, 18, 12
    inter = torch.rand(J, 2) * torch.tensor([2.5, 2.7]) + torch.tensor([55.5, 10.3])
    ctx_km = torch.randn(B, T, 2)
    ctx_kin = torch.randn(B, T, 3)
    ll = torch.rand(B, T, 2) * torch.tensor([2.5, 2.7]) + torch.tensor([55.5, 10.3])
    nbr = torch.randn(B, T, K, N_NBR_FEAT)
    mask = torch.rand(B, T, K) > 0.4

    for name, kw in [("full", {}),
                     ("4-Fs", {"use_intersections": False}),
                     ("Without-SE", {"spatial": False}),
                     ("Without-TE", {"temporal": False}),
                     ("SSI-Prediction", {"iterative": True})]:
        m = GATransformer(n_pred=P, obs_len=T, intersections=inter, **kw).to(device)
        y = m(ctx_km, ctx_kin, ll, nbr, mask)
        n = sum(p.numel() for p in m.parameters())
        assert y.shape == (B, P, 2), f"{name}: {y.shape}"
        print(f"  {name:16s} out {tuple(y.shape)}  {n/1e6:.2f}M params  "
              f"d_in {m.d_in}")

    # An all-empty neighbourhood must not produce NaN.
    m = GATransformer(n_pred=P, obs_len=T, intersections=inter).to(device)
    y = m(ctx_km, ctx_kin, ll, nbr, torch.zeros(B, T, K, dtype=torch.bool))
    assert torch.isfinite(y).all(), "empty neighbourhood produced NaN"
    print("  empty neighbourhood -> finite output")
    print("shapes OK")


if __name__ == "__main__":
    test_shapes()
