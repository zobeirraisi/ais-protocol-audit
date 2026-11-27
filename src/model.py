"""Compact AIS trajectory transformer with a swappable positional-encoding arm.

The PE arm is the validation-sprint variable (PLAN.md C1):
  - "index_learned": learned positional embedding by token order (the naive
    baseline the field uses) + standard attention.
  - "time_rope": rotary embedding applied on the *continuous timestamp* (Δt in
    minutes) of each report, so irregular gaps are encoded natively.
  - "index_rope": rotary on the integer token index (control: rope but no time).
  - "time_linear": additive positional embedding that is a learned *linear*
    function of the continuous timestamp, PE(t) = w*t + b with w, b in R^d.
    This is the CTLPE form (Kim & Lee, arXiv:2409.20092), which argues on both
    theoretical and empirical grounds that a linear continuous-time function is
    the right positional embedding under irregular sampling. It separates
    "continuous-time encoding" from "rotary": time_rope is continuous-time and
    multiplicative/periodic, time_linear is continuous-time and additive/monotone.
  - "none": no positional information (ablation).

The encoder body (`AISEncoder`) is shared by the prediction model
(`AISTrajModel`) and the masked-pretraining model (`PretrainModel`) so encoder
weights transfer between them (C2 reshape).
"""
import torch
import torch.nn as nn


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q, k, positions, base=10000.0):
    """Apply rotary embedding to q, k using per-token `positions` [B, T].

    q, k: [B, H, T, Dh] (Dh even). positions are in arbitrary units (minutes for
    time_rope, index for index_rope).
    """
    B, H, T, Dh = q.shape
    device, dtype = q.device, q.dtype
    inv_freq = base ** (-torch.arange(0, Dh, 2, device=device, dtype=torch.float32) / Dh)
    freqs = positions.float()[:, :, None] * inv_freq[None, None, :]  # [B, T, Dh/2]
    emb = torch.cat((freqs, freqs), dim=-1)                          # [B, T, Dh]
    cos = emb.cos()[:, None, :, :].to(dtype)                         # [B, 1, T, Dh]
    sin = emb.sin()[:, None, :, :].to(dtype)
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k


class SelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask, rope_pos=None):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                 # [B, H, T, Dh]
        if rope_pos is not None:
            q, k = apply_rope(q, k, rope_pos)
        attn = (q @ k.transpose(-2, -1)) / (self.dh ** 0.5)  # [B, H, T, T]
        if key_padding_mask is not None:                 # True = pad -> mask out
            attn = attn.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.proj(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(ff, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask, rope_pos=None):
        x = x + self.drop(self.attn(self.norm1(x), key_padding_mask, rope_pos))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class AISEncoder(nn.Module):
    """Token features -> per-token hidden states. Shared across tasks."""

    def __init__(self, n_feat, pe_mode="time_rope", d_model=128, n_heads=4,
                 n_layers=3, ff=256, dropout=0.1, max_tokens=48):
        super().__init__()
        self.pe_mode = pe_mode
        self.in_proj = nn.Linear(n_feat, d_model)
        self.pos_emb = nn.Embedding(max_tokens, d_model) if pe_mode == "index_learned" else None
        if pe_mode == "time_linear":
            # CTLPE: PE(t) = w*t + b, linear in continuous time. Initialised at the
            # scale of the learned index embedding (N(0,1) default) divided by the
            # context length in minutes, so the two arms start with comparable
            # positional signal magnitude rather than one being swamped at init.
            self.time_w = nn.Parameter(torch.randn(d_model) / 20.0)
            self.time_b = nn.Parameter(torch.zeros(d_model))
        self.mask_token = nn.Parameter(torch.zeros(d_model))  # used only during pretraining
        # Group-wise masking (GMAE-REx style) replaces a *feature group* inside a
        # report rather than the whole report, so it acts in input-feature space
        # before the projection. One learned replacement value per feature
        # column, used only for the columns of a masked group.
        self.feat_mask = nn.Parameter(torch.zeros(n_feat))
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, ff, dropout)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, tok_dt, mask, content_mask=None, feat_mask=None):
        """x:[B,T,F] tok_dt:[B,T] sec  mask:[B,T] 1=real.

        content_mask [B,T] bool (True = content-masked for pretraining): the
        report's features are replaced by a learned mask token *after* input
        projection, but its position (PE) is kept. This is report-wise masking.

        feat_mask [B,T,F] bool (True = that feature of that report is masked):
        group-wise masking, applied in input-feature space *before* the
        projection so that the unmasked features of the same report still reach
        the encoder. The two are mutually exclusive in practice; if both are
        given, feat_mask is applied first and content_mask then overrides whole
        reports. -> h:[B,T,d_model].
        """
        key_pad = mask < 0.5
        if feat_mask is not None:
            x = torch.where(feat_mask, self.feat_mask.to(x.dtype), x)
        h = self.in_proj(x)
        if content_mask is not None:
            h = torch.where(content_mask[:, :, None], self.mask_token, h)
        rope_pos = None
        if self.pe_mode == "index_learned":
            idx = torch.arange(x.size(1), device=x.device)
            h = h + self.pos_emb(idx)[None]
        elif self.pe_mode == "time_linear":
            t_min = (tok_dt / 60.0)[:, :, None]           # minutes, same unit as time_rope
            h = h + t_min * self.time_w + self.time_b
        elif self.pe_mode == "time_rope":
            rope_pos = tok_dt / 60.0                      # minutes
        elif self.pe_mode == "index_rope":
            rope_pos = torch.arange(x.size(1), device=x.device).float()[None].expand(x.size(0), -1)
        for layer in self.layers:
            h = layer(h, key_pad, rope_pos)
        return self.norm(h)


class RecurrentEncoder(nn.Module):
    """LSTM/GRU sequence encoder exposing the same interface as `AISEncoder`.

    Provides the recurrent architecture family that dominated AIS trajectory
    prediction before transformers, as a like-for-like comparator: the input
    projection, hidden width, depth, dropout, pooling and prediction head are
    all identical to the transformer arms, so the sequence mixer is the only
    variable. Windows are left-padded, so padded steps are zeroed before the
    recurrence to keep them from perturbing the hidden state.
    """

    def __init__(self, n_feat, cell="lstm", d_model=128, n_layers=3,
                 dropout=0.1, **_):
        super().__init__()
        self.in_proj = nn.Linear(n_feat, d_model)
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(d_model, d_model, num_layers=n_layers, batch_first=True,
                       dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, tok_dt, mask, content_mask=None):
        h = self.in_proj(x) * mask[:, :, None]
        h, _ = self.rnn(h)
        return self.norm(h)


def build_encoder(n_feat, arch="transformer", pe_mode="time_rope", d_model=128,
                  n_heads=4, n_layers=3, ff=256, dropout=0.1, max_tokens=48):
    if arch in ("lstm", "gru"):
        return RecurrentEncoder(n_feat, cell=arch, d_model=d_model,
                                n_layers=n_layers, dropout=dropout)
    return AISEncoder(n_feat, pe_mode, d_model, n_heads, n_layers, ff,
                      dropout, max_tokens)


class CatEncoder(nn.Module):
    """Two independently pretrained encoders side by side; token states are
    concatenated -> [B, T, 2*d_model]. The "why not just use both encoders"
    baseline (arm Cat) of the combined-pretext experiment: twice the
    parameters and two forward passes, against one jointly trained encoder."""

    def __init__(self, n_feat, pe_mode="time_rope", d_model=128, n_heads=4,
                 n_layers=3, ff=256, dropout=0.1, max_tokens=48):
        super().__init__()
        self.a = AISEncoder(n_feat, pe_mode, d_model, n_heads, n_layers, ff,
                            dropout, max_tokens)
        self.b = AISEncoder(n_feat, pe_mode, d_model, n_heads, n_layers, ff,
                            dropout, max_tokens)

    def forward(self, x, tok_dt, mask, content_mask=None, feat_mask=None):
        return torch.cat([self.a(x, tok_dt, mask, content_mask, feat_mask),
                          self.b(x, tok_dt, mask, content_mask, feat_mask)], dim=-1)


class AISTrajModel(nn.Module):
    """Encoder + masked-mean pool + horizon-conditioned head -> ENU km offset."""

    def __init__(self, n_feat, pe_mode="time_rope", d_model=128, n_heads=4,
                 n_layers=3, ff=256, dropout=0.1, max_tokens=48,
                 arch="transformer", cat=False):
        super().__init__()
        if cat:
            self.encoder = CatEncoder(n_feat, pe_mode, d_model, n_heads,
                                      n_layers, ff, dropout, max_tokens)
        else:
            self.encoder = build_encoder(n_feat, arch, pe_mode, d_model, n_heads,
                                         n_layers, ff, dropout, max_tokens)
        h_dim = 2 * d_model if cat else d_model
        self.head = nn.Sequential(nn.Linear(h_dim + 1, ff), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(ff, 2))

    def forward(self, x, tok_dt, mask, horizon):
        h = self.encoder(x, tok_dt, mask)
        m = mask[:, :, None]
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)  # masked mean
        cond = torch.cat([pooled, (horizon / 3600.0)[:, None]], dim=1)
        return self.head(cond)                            # [B, 2] ENU km offset


class AISClassifier(nn.Module):
    """Encoder + masked-mean pool + linear head -> vessel-type logits.
    Shares `encoder` with AISTrajModel/PretrainModel for weight transfer (C3)."""

    def __init__(self, n_feat, n_classes, pe_mode="time_rope", d_model=128,
                 n_heads=4, n_layers=3, ff=256, dropout=0.1, max_tokens=48,
                 cat=False):
        super().__init__()
        enc = CatEncoder if cat else AISEncoder
        self.encoder = enc(n_feat, pe_mode, d_model, n_heads, n_layers,
                           ff, dropout, max_tokens)
        h_dim = 2 * d_model if cat else d_model
        self.head = nn.Sequential(nn.Linear(h_dim, ff), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(ff, n_classes))

    def forward(self, x, tok_dt, mask):
        h = self.encoder(x, tok_dt, mask)
        m = mask[:, :, None]
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return self.head(pooled)                          # [B, n_classes]


class ContrastiveModel(nn.Module):
    """Encoder + projection head -> L2-normalized embedding, for same-vessel
    contrastive pretraining (SimCLR/NT-Xent). Shares `encoder` for transfer."""

    def __init__(self, n_feat, proj_dim=64, pe_mode="time_rope", d_model=128,
                 n_heads=4, n_layers=3, ff=256, dropout=0.1, max_tokens=48):
        super().__init__()
        self.encoder = AISEncoder(n_feat, pe_mode, d_model, n_heads, n_layers,
                                  ff, dropout, max_tokens)
        self.projector = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                       nn.Linear(d_model, proj_dim))

    def forward(self, x, tok_dt, mask):
        h = self.encoder(x, tok_dt, mask)
        m = mask[:, :, None]
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        z = self.projector(pooled)
        return nn.functional.normalize(z, dim=-1)         # [B, proj_dim]


class PretrainModel(nn.Module):
    """Encoder + token-wise head reconstructing (east, north, sog, cog) of
    masked reports. Shares `encoder` submodule with AISTrajModel."""

    def __init__(self, n_feat, n_recon=5, pe_mode="time_rope", d_model=128,
                 n_heads=4, n_layers=3, ff=256, dropout=0.1, max_tokens=48):
        super().__init__()
        self.encoder = AISEncoder(n_feat, pe_mode, d_model, n_heads, n_layers,
                                  ff, dropout, max_tokens)
        self.recon = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(ff, n_recon))

    def forward(self, x, tok_dt, mask, content_mask=None, feat_mask=None):
        h = self.encoder(x, tok_dt, mask, content_mask, feat_mask)
        return self.recon(h)                              # [B, T, n_recon]


# Parameters added to AISEncoder after some checkpoints were already written.
# `feat_mask` is the learned group-mask token introduced for the masking-
# granularity ablation; it is read only when a feature mask is passed, so a
# checkpoint that predates it is still exactly the model that was trained.
# Without this allowance, every pre-existing checkpoint (contrastive,
# report-wise masked) fails a strict load against the current class.
POST_HOC_PARAMS = {"feat_mask"}


def load_encoder_state(module, state, what="encoder"):
    """Load encoder weights, tolerating only known post-hoc additions.

    A blanket strict=False would silently accept a genuine mismatch --- a
    changed d_model, a renamed layer --- and train on a partly random encoder
    while reporting it as pretrained. The missing set is therefore checked
    against an explicit allowlist and anything else still fails loudly.
    """
    result = module.load_state_dict(state, strict=False)
    missing = set(result.missing_keys) - POST_HOC_PARAMS
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"{what}: state_dict mismatch beyond known post-hoc parameters "
            f"(missing={sorted(missing)}, unexpected={sorted(result.unexpected_keys)})")
    if result.missing_keys:
        print(f"  [{what}] checkpoint predates {sorted(result.missing_keys)}; "
              f"unused on this path, left at initialisation", flush=True)


def load_pretrained(model, cfg, root, device):
    """Load `pretrained` (one encoder) or `pretrained_cat` ([M, C] -> CatEncoder
    halves a, b) into model.encoder. Returns a short description for the log."""
    if cfg.get("pretrained_cat"):
        pa, pb = cfg["pretrained_cat"]
        load_encoder_state(model.encoder.a, torch.load(root / pa, map_location=device)["encoder"],
                           cfg["name"] + ":a")
        load_encoder_state(model.encoder.b, torch.load(root / pb, map_location=device)["encoder"],
                           cfg["name"] + ":b")
        return f"cat[{pa}, {pb}]"
    if cfg.get("pretrained"):
        ckpt = torch.load(root / cfg["pretrained"], map_location=device)
        load_encoder_state(model.encoder, ckpt["encoder"], cfg["name"])
        return cfg["pretrained"]
    return None
