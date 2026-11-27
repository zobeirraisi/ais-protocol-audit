"""Reimplementation of MGFormer (Guo et al., Ocean Engineering 2026) for the comparator study.

REIMPLEMENTATION FIDELITY. The source article is paywalled and no reference
implementation is public, so this file is built from the published description
(title, abstract, highlights) plus standard practice for each named component:

  SPECIFIED  Waypoints extracted from large-scale crowdsourced vessel
             trajectories form a maritime spatial graph; a GGNN learns global
             structural relationships among the nodes, giving graph-level priors
             that reflect collective transfer patterns.
  SPECIFIED  A multi-feature sequential representation unifying and fusing
             heterogeneous multi-factor features.
  SPECIFIED  A Transformer framework with bidirectional encoding and multi-task
             decoding.
  SPECIFIED  Spatial transfer constraints and motion constraints, used to
             improve imputation accuracy and motion consistency.
  RECONSTRUCTED  Waypoint extraction (k-means over observed positions, see
             `windows_impute.py`), the GGNN's propagation depth and width, how
             the graph prior is injected into the sequence, the concrete form of
             the two constraints, the decoder head structure, and every training
             hyper-parameter.

Concretely, the reconstruction reads:

  graph prior      each *observed* step is tagged with its nearest waypoint and
                   receives that waypoint's GGNN embedding;
  transfer prior   the last waypoint before the gap and the first one after it
                   are pooled into a transfer context added to every masked
                   step -- the "spatial transfer constraint", which is what lets
                   the model use route structure across a gap it cannot see;
  motion constraint an auxiliary loss requiring the displacement between
                   consecutive imputed positions to agree with the speed and
                   course the motion head predicts at the same steps.

Two ablations share this file so that the graph's contribution is measurable
rather than assumed: `graph=False` removes the waypoint/GGNN path entirely,
leaving the bidirectional transformer and the multi-feature representation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# 10-minute grid; 1 knot = 1.852 km/h, so one step at 1 knot covers this far.
KM_PER_KNOT_STEP = 1.852 / 6.0
POS_SCALE_KM = 20.0
SOG_SCALE_KNOTS = 20.0


class GGNN(nn.Module):
    """Gated graph neural network over the waypoint graph.

    Node states start from a learned table and are refined for `n_steps`
    propagations, each gathering incoming and outgoing neighbour messages and
    folding them into the state with a GRU cell -- the standard GGNN recurrence.
    Both edge directions are kept and normalized separately, so a waypoint's
    embedding reflects where traffic arrives from as well as where it departs to.
    """

    def __init__(self, n_nodes, d_graph, edge_index, edge_weight, n_steps=3):
        super().__init__()
        self.n_nodes, self.n_steps = n_nodes, n_steps
        self.emb = nn.Embedding(n_nodes, d_graph)
        self.w_in = nn.Linear(d_graph, d_graph, bias=False)
        self.w_out = nn.Linear(d_graph, d_graph, bias=False)
        self.cell = nn.GRUCell(2 * d_graph, d_graph)
        src, dst = edge_index[:, 0].long(), edge_index[:, 1].long()
        w = edge_weight.float()
        self.register_buffer("src", src)
        self.register_buffer("dst", dst)
        # Row-normalize each direction so high-traffic waypoints do not swamp
        # the propagation purely through edge count.
        self.register_buffer("w_fwd", w / self._rowsum(w, src, n_nodes)[src])
        self.register_buffer("w_bwd", w / self._rowsum(w, dst, n_nodes)[dst])

    @staticmethod
    def _rowsum(w, idx, n):
        s = torch.zeros(n, dtype=w.dtype, device=w.device).index_add_(0, idx, w)
        return s.clamp(min=1e-6)

    def forward(self):
        h = self.emb.weight
        for _ in range(self.n_steps):
            m_out = torch.zeros_like(h).index_add_(
                0, self.dst, self.w_fwd[:, None] * self.w_out(h)[self.src])
            m_in = torch.zeros_like(h).index_add_(
                0, self.src, self.w_bwd[:, None] * self.w_in(h)[self.dst])
            h = self.cell(torch.cat([m_in, m_out], dim=-1), h)
        return h                                            # [n_nodes, d_graph]


class MGFormer(nn.Module):
    """Graph-enhanced bidirectional transformer for long-range gap imputation.

    Inputs are the *observed* part of a window only; masked steps carry a learned
    token plus their position, and never see their own coordinates or waypoint.
    Outputs are per-step position (ENU km offsets from the last observed report
    before the gap) and motion (speed, course as sine/cosine).
    """

    N_FEAT = 7      # east, north, sog, cos cog, sin cog, observed flag, step/T

    def __init__(self, n_nodes, edge_index, edge_weight, total_steps=36,
                 d_model=128, n_heads=4, n_layers=4, ff=256, dropout=0.1,
                 d_graph=64, ggnn_steps=3, graph=True):
        super().__init__()
        self.graph = graph
        self.in_proj = nn.Linear(self.N_FEAT, d_model)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        self.pos_emb = nn.Embedding(total_steps, d_model)
        if graph:
            self.ggnn = GGNN(n_nodes, d_graph, edge_index, edge_weight, ggnn_steps)
            self.node_proj = nn.Linear(d_graph, d_model)
            self.transfer = nn.Sequential(nn.Linear(2 * d_graph, d_model), nn.GELU(),
                                          nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers,
                                             norm=nn.LayerNorm(d_model))
        # Multi-task decoding: position and motion get separate heads over the
        # shared bidirectional representation.
        self.pos_head = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(ff, 2))
        self.motion_head = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(ff, 3))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, feat, missing, waypoint, entry_wp, exit_wp):
        """feat [B,T,7] (masked steps already zeroed), missing [B,T] bool,
        waypoint [B,T] long, entry/exit_wp [B] long -> (pos [B,T,2], motion [B,T,3])."""
        B, T, _ = feat.shape
        h = self.in_proj(feat)
        h = torch.where(missing[:, :, None], self.mask_token.to(h.dtype), h)
        h = h + self.pos_emb(torch.arange(T, device=feat.device))[None]
        if self.graph:
            nodes = self.ggnn()
            # Observed steps get their own waypoint embedding; masked steps get
            # the transfer context of the two waypoints bracketing the gap.
            wp_emb = self.node_proj(nodes)[waypoint]                 # [B, T, d]
            ctx = self.transfer(torch.cat([nodes[entry_wp], nodes[exit_wp]], dim=-1))
            h = h + torch.where(missing[:, :, None], ctx[:, None, :].expand(-1, T, -1),
                                wp_emb.to(h.dtype))
        h = self.encoder(h)
        return self.pos_head(h), self.motion_head(h)


class ImputeTransformer(nn.Module):
    """This paper's encoder on the imputation task, at matched capacity.

    The masked pretext of Section 'Pretraining objectives' reconstructs randomly
    hidden reports, so the encoder is already an imputation model; running it
    here means the in-house reference and the published comparator are measured
    on the same holes. The positional-encoding arm is exposed because it is the
    variable this paper's main ablation tests, and a regular 10-minute grid is
    exactly the setting in which index and timestamp carry the same information.
    """

    N_FEAT = MGFormer.N_FEAT

    def __init__(self, total_steps=36, d_model=128, n_heads=4, n_layers=4,
                 ff=256, dropout=0.1, pe_mode="index_learned", **_):
        super().__init__()
        from model import AISEncoder
        self.encoder = AISEncoder(self.N_FEAT, pe_mode, d_model, n_heads,
                                  n_layers, ff, dropout, max_tokens=total_steps)
        self.pos_head = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(ff, 2))
        self.motion_head = nn.Sequential(nn.Linear(d_model, ff), nn.GELU(),
                                         nn.Dropout(dropout), nn.Linear(ff, 3))

    def forward(self, feat, missing, waypoint, entry_wp, exit_wp):
        B, T, _ = feat.shape
        tok_dt = (torch.arange(T, device=feat.device, dtype=feat.dtype)
                  * 600.0)[None].expand(B, -1)
        keep = torch.ones(B, T, device=feat.device, dtype=feat.dtype)
        h = self.encoder(feat, tok_dt, keep, content_mask=missing)
        return self.pos_head(h), self.motion_head(h)


def build_features(seq, missing):
    """Window -> (features, targets, origin) in the model's local ENU frame.

    The frame is anchored on the last observed report before the gap, so every
    window is centred on the point the imputation starts from and the network
    never has to represent an absolute position in the North Sea.
    """
    lat, lon, sog, cog = seq[..., 0], seq[..., 1], seq[..., 2], seq[..., 3]
    # Anchor = last observed step before the first missing one.
    first_missing = missing.float().argmax(dim=1)                 # [B]
    anchor = (first_missing - 1).clamp(min=0)
    b = torch.arange(len(seq), device=seq.device)
    lat0, lon0 = lat[b, anchor], lon[b, anchor]
    east = (lon - lon0[:, None]) * 111.320 * torch.cos(torch.deg2rad(lat0))[:, None]
    north = (lat - lat0[:, None]) * 110.574
    cr = torch.deg2rad(cog)
    obs = (~missing).to(seq.dtype)
    T = seq.shape[1]
    steps = (torch.arange(T, device=seq.device, dtype=seq.dtype) / T)[None].expand(len(seq), -1)
    raw = torch.stack([east / POS_SCALE_KM, north / POS_SCALE_KM,
                       sog / SOG_SCALE_KNOTS, torch.cos(cr), torch.sin(cr)], dim=-1)
    feat = torch.cat([raw * obs[..., None], obs[..., None], steps[..., None]], dim=-1)
    target = torch.stack([east / POS_SCALE_KM, north / POS_SCALE_KM,
                          sog / SOG_SCALE_KNOTS, torch.cos(cr), torch.sin(cr)], dim=-1)
    return feat, target, (lat0, lon0)


def gap_endpoints(waypoint, missing):
    """Waypoint ids bracketing the gap: last observed before, first after."""
    b = torch.arange(len(missing), device=missing.device)
    first = missing.float().argmax(dim=1)
    last = missing.shape[1] - 1 - missing.flip(1).float().argmax(dim=1)
    entry = waypoint[b, (first - 1).clamp(min=0)]
    exit_ = waypoint[b, (last + 1).clamp(max=missing.shape[1] - 1)]
    return entry.long(), exit_.long()


def article_loss(pos, motion, target, missing, alpha=5.0):
    """The loss MGFormer's article specifies (Section 4.3.2, Eq. 16-17):
    `alpha` * positional loss + SOG MSE + periodic COG MSE (cos/sin), with alpha=5
    on the position. Position error is the squared Euclidean error in the
    normalized ENU frame (a distance-based loss); there is no motion-consistency
    term -- that one is this reconstruction's own reading of the article's
    "motion constraints", so the article-spec arm drops it.
    """
    m = missing.unsqueeze(-1)
    n = m.sum().clamp(min=1)
    geo = (((pos - target[..., :2]) ** 2).sum(-1, keepdim=True) * m).sum() / n
    sog = (((motion[..., 0:1] - target[..., 2:3]) ** 2) * m).sum() / n
    cog = (((motion[..., 1:3] - target[..., 3:5]) ** 2).sum(-1, keepdim=True) * m).sum() / n
    return alpha * geo + sog + cog, {"pos": geo.item(), "motion": (sog + cog).item(),
                                     "consist": 0.0}


def imputation_loss(pos, motion, target, missing, w_motion=0.5, w_consist=0.1):
    """Position + motion reconstruction, plus the motion-consistency constraint.

    The constraint ties the two decoding tasks together: the step-to-step
    displacement the position head produces must agree with the speed and course
    the motion head produces at the same step. Without it the two heads are free
    to disagree, which is what the source's "motion consistency" addresses.
    """
    m = missing.unsqueeze(-1)
    pos_l = (F.smooth_l1_loss(pos, target[..., :2], reduction="none") * m).sum() / m.sum().clamp(min=1) / 2
    mot_l = (F.smooth_l1_loss(motion, target[..., 2:], reduction="none") * m).sum() / m.sum().clamp(min=1) / 3

    # Implied displacement over one 10-minute step, in the same normalized units.
    sog_km = motion[..., 0] * SOG_SCALE_KNOTS * KM_PER_KNOT_STEP / POS_SCALE_KM
    cos_c, sin_c = motion[..., 1], motion[..., 2]
    norm = torch.sqrt(cos_c ** 2 + sin_c ** 2).clamp(min=1e-6)
    implied = torch.stack([sog_km * sin_c / norm, sog_km * cos_c / norm], dim=-1)
    actual = pos[:, 1:] - pos[:, :-1]
    pair = (missing[:, 1:] & missing[:, :-1]).unsqueeze(-1)
    con_l = (F.smooth_l1_loss(actual, implied[:, :-1], reduction="none") * pair).sum() \
        / pair.sum().clamp(min=1) / 2
    return pos_l + w_motion * mot_l + w_consist * con_l, {
        "pos": pos_l.item(), "motion": mot_l.item(), "consist": con_l.item()}


def linear_interpolation(target, missing):
    """Straight-line fill between the observed steps bracketing the gap.

    The reference every imputation paper reports against, and the thing a
    practitioner would actually do. Operates in the same normalized ENU frame as
    the models, so its error is directly comparable.
    """
    B, T, _ = target.shape
    b = torch.arange(B, device=target.device)
    first = missing.float().argmax(dim=1)
    last = T - 1 - missing.flip(1).float().argmax(dim=1)
    lo, hi = (first - 1).clamp(min=0), (last + 1).clamp(max=T - 1)
    p0, p1 = target[b, lo, :2], target[b, hi, :2]
    t = torch.arange(T, device=target.device, dtype=target.dtype)[None]
    frac = ((t - lo[:, None].to(t.dtype))
            / (hi - lo)[:, None].to(t.dtype).clamp(min=1)).clamp(0, 1)
    return p0[:, None, :] + frac[..., None] * (p1 - p0)[:, None, :]
