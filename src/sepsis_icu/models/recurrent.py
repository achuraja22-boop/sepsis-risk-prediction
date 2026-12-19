"""PyTorch GRU-D (exponential input & hidden-state decay) and Masked LSTM sequence models.

Implements Che et al., Scientific Reports (2018) "Recurrent Neural Networks for
Multivariate Time Series with Missing Values" cleanly and efficiently on CPU/GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

from sepsis_icu.features import SequenceCohortTensors, SequenceNormalizationStats, build_sequence_tensors


class GRUDCell(nn.Module):
    """Single-step GRU-D recurrent cell operating on decayed inputs and decayed hidden states."""

    def __init__(self, input_dim: int, static_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.static_dim = static_dim
        self.hidden_dim = hidden_dim

        # Diagonal input-decay parameters: gamma_x = exp(-max(0, w_x * delta + b_x))
        self.w_gamma_x = nn.Parameter(torch.empty(input_dim).uniform_(0.04, 0.22))
        self.b_gamma_x = nn.Parameter(torch.zeros(input_dim))

        # Hidden-state decay parameters: gamma_h = exp(-max(0, W_h @ delta + b_h))
        self.gamma_h_proj = nn.Linear(input_dim, hidden_dim)
        nn.init.uniform_(self.gamma_h_proj.weight, 0.0, 0.04)
        nn.init.zeros_(self.gamma_h_proj.bias)

        # GRU input combines [x_hat (D), mask (D), static_seq (S)]
        u_dim = 2 * input_dim + static_dim
        self.input_proj = nn.Linear(u_dim, 3 * hidden_dim)
        self.hidden_proj = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def compute_input_decay(self, delta: torch.Tensor) -> torch.Tensor:
        """Compute per-channel exponential decay gamma_x in (0, 1]."""
        return torch.exp(-F.relu(delta * self.w_gamma_x + self.b_gamma_x))

    def compute_hidden_decay(self, delta: torch.Tensor) -> torch.Tensor:
        """Compute hidden-state exponential decay gamma_h in (0, 1]."""
        return torch.exp(-F.relu(self.gamma_h_proj(delta)))

    def forward_sequence(
        self,
        x_last: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static_seq: torch.Tensor,
        x_mean: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Vectorized pre-projection + sequential GRU-D recurrence over (B, T, ...)."""
        B, T, D = x_last.shape
        if x_mean is None:
            x_mean_b = torch.zeros(1, 1, D, device=x_last.device, dtype=x_last.dtype)
        else:
            x_mean_b = x_mean.view(1, 1, D)

        # Clamp huge gaps softly at 168h (7 days) to avoid overflow while keeping full saturation
        delta_c = torch.clamp(delta, min=0.0, max=168.0)
        gamma_x = self.compute_input_decay(delta_c)  # (B, T, D)
        x_hat = mask * x_last + (1.0 - mask) * (gamma_x * x_last + (1.0 - gamma_x) * x_mean_b)

        u_seq = torch.cat([x_hat, mask, static_seq], dim=-1)  # (B, T, 2D + S)
        u_gates = self.input_proj(self.dropout(u_seq))       # (B, T, 3H)
        gamma_h = self.compute_hidden_decay(delta_c)         # (B, T, H)

        h = torch.zeros(B, self.hidden_dim, device=x_last.device, dtype=x_last.dtype)
        outputs = []
        H = self.hidden_dim

        for t in range(T):
            h_tilde = gamma_h[:, t, :] * h
            u_t = u_gates[:, t, :]
            h_t = self.hidden_proj(h_tilde)

            u_z, u_r, u_n = u_t[:, :H], u_t[:, H : 2 * H], u_t[:, 2 * H :]
            h_z, h_r, h_n = h_t[:, :H], h_t[:, H : 2 * H], h_t[:, 2 * H :]

            z_t = torch.sigmoid(u_z + h_z)
            r_t = torch.sigmoid(u_r + h_r)
            n_t = torch.tanh(u_n + r_t * h_n)
            h = (1.0 - z_t) * n_t + z_t * h_tilde
            outputs.append(h)

        return torch.stack(outputs, dim=1)  # (B, T, H)


class GRUDClassifier(nn.Module):
    """Full GRU-D clinical sequence model outputting hourly sepsis log-odds."""

    def __init__(self, input_dim: int, static_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.cell = GRUDCell(input_dim=input_dim, static_dim=static_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_last: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static_seq: torch.Tensor,
    ) -> torch.Tensor:
        h_seq = self.cell.forward_sequence(x_last, mask, delta, static_seq)
        logits = self.head(self.norm(h_seq)).squeeze(-1)
        return logits


class MaskedLSTMClassifier(nn.Module):
    """Concatenated-input Masked LSTM baseline: u_t = [x_ffill, m_t, log1p(delta_t), static]."""

    def __init__(
        self,
        input_dim: int,
        static_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        in_features = 3 * input_dim + static_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_ffill: torch.Tensor,
        mask: torch.Tensor,
        delta: torch.Tensor,
        static_seq: torch.Tensor,
    ) -> torch.Tensor:
        delta_log = torch.log1p(torch.clamp(delta, min=0.0, max=168.0))
        u_seq = torch.cat([x_ffill, mask, delta_log, static_seq], dim=-1)
        emb = self.in_proj(u_seq)
        h_seq, _ = self.lstm(emb)
        logits = self.head(self.norm(h_seq)).squeeze(-1)
        return logits


@dataclass
class RecurrentTrainerConfig:
    hidden_dim: int = 64
    dropout: float = 0.2
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 18
    patience: int = 4
    max_train_seq_len: int = 120
    max_pos_weight: float = 10.0
    seed: int = 42


@dataclass
class RecurrentWrapper:
    """Trained PyTorch GRU-D or Masked LSTM model bundled with fold normalization stats."""

    model_type: str  # "grud" or "masked_lstm"
    stats: SequenceNormalizationStats
    hidden_dim: int
    dropout: float
    state_dict: Dict[str, torch.Tensor]
    train_history: List[Dict[str, float]] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    def build_module(self) -> nn.Module:
        input_dim = len(self.stats.ts_cols)
        static_dim = len(self.stats.static_cols) + 2
        if self.model_type == "grud":
            mod: nn.Module = GRUDClassifier(input_dim, static_dim, hidden_dim=self.hidden_dim, dropout=self.dropout)
        elif self.model_type == "masked_lstm":
            mod = MaskedLSTMClassifier(input_dim, static_dim, hidden_dim=self.hidden_dim, dropout=self.dropout)
        else:
            raise ValueError(f"Unsupported recurrent model_type: {self.model_type}")
        mod.load_state_dict(self.state_dict)
        mod.eval()
        return mod

    def predict_tensors(self, tensors: SequenceCohortTensors, batch_size: int = 128) -> np.ndarray:
        """Predict flattened hourly sepsis probabilities aligned with `valid_mask == 1`."""
        module = self.build_module()
        N = len(tensors.stay_ids)
        probs_flat: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, N, batch_size):
                end = min(N, start + batch_size)
                T_batch = int(np.max(tensors.lengths[start:end]))
                x_b = torch.from_numpy(tensors.x_last[start:end, :T_batch])
                m_b = torch.from_numpy(tensors.mask[start:end, :T_batch])
                d_b = torch.from_numpy(tensors.delta[start:end, :T_batch])
                s_b = torch.from_numpy(tensors.static_seq[start:end, :T_batch])
                logits = module(x_b, m_b, d_b, s_b)
                probs = torch.sigmoid(logits).cpu().numpy()
                for j in range(end - start):
                    L = int(tensors.lengths[start + j])
                    probs_flat.append(np.clip(probs[j, :L], 1e-7, 1.0 - 1e-7))

        return np.concatenate(probs_flat) if probs_flat else np.empty((0,), dtype=np.float64)

    def predict_stay_dataframe(self, stay_df) -> np.ndarray:
        """Predict hourly probabilities for a single-stay DataFrame (sorted by hour_idx)."""
        tensors = build_sequence_tensors(stay_df, self.stats, max_seq_len=None)
        return self.predict_tensors(tensors, batch_size=1)

    def get_learned_decay_rates(self) -> List[Dict[str, float]]:
        """Extract learned GRU-D input decay slopes, effective weights at 6h/12h, and half-lives."""
        if self.model_type != "grud":
            return []
        module = self.build_module()
        assert isinstance(module, GRUDClassifier)
        w = module.cell.w_gamma_x.detach().cpu().numpy()
        b = module.cell.b_gamma_x.detach().cpu().numpy()

        rows: List[Dict[str, float]] = []
        for name, wi, bi in zip(self.stats.ts_cols, w, b):
            wi_f = float(wi)
            bi_f = float(bi)
            g6 = float(np.exp(-max(0.0, wi_f * 6.0 + bi_f)))
            g12 = float(np.exp(-max(0.0, wi_f * 12.0 + bi_f)))
            g24 = float(np.exp(-max(0.0, wi_f * 24.0 + bi_f)))
            eff_rate = max(wi_f, 1e-4) if wi_f > 0 else 1e-4
            half_life = float(np.log(2.0) / eff_rate) if wi_f > 1e-3 else 999.0
            rows.append({
                "feature": name,
                "w_gamma_x": round(wi_f, 4),
                "b_gamma_x": round(bi_f, 4),
                "gamma_at_6h": round(g6, 4),
                "gamma_at_12h": round(g12, 4),
                "gamma_at_24h": round(g24, 4),
                "half_life_hours": round(min(half_life, 200.0), 2),
            })
        rows.sort(key=lambda r: r["half_life_hours"])
        return rows

    def explain_stay_temporal(self, stay_df, target_hour: Optional[int] = None, top_k: int = 6) -> List[Dict[str, object]]:
        """Compute input-saliency attribution (|grad * input|) for a stay at target_hour."""
        tensors = build_sequence_tensors(stay_df, self.stats, max_seq_len=None)
        module = self.build_module()
        T = int(tensors.lengths[0])
        h_idx = T - 1 if target_hour is None else min(max(int(target_hour), 0), T - 1)

        x = torch.from_numpy(tensors.x_last[:, :T]).requires_grad_(True)
        m = torch.from_numpy(tensors.mask[:, :T])
        d = torch.from_numpy(tensors.delta[:, :T])
        s = torch.from_numpy(tensors.static_seq[:, :T])

        logits = module(x, m, d, s)
        score = logits[0, h_idx]
        module.zero_grad()
        score.backward()

        grad = x.grad.detach().cpu().numpy()[0]  # (T, D)
        val = tensors.x_last[0, :T]
        # Aggregate cumulative temporal contribution over causal prefix [0..h_idx]
        contrib = np.sum(grad[: h_idx + 1] * val[: h_idx + 1], axis=0)
        # Fallback to sensitivity magnitude if standardized value is 0 (empirical mean)
        mag = np.where(np.abs(contrib) > 1e-6, contrib, np.sum(np.abs(grad[: h_idx + 1]), axis=0) * 0.1)

        order = np.argsort(np.abs(mag))[::-1][:top_k]
        out: List[Dict[str, object]] = []
        for idx in order:
            c_val = float(contrib[idx])
            out.append({
                "feature": self.stats.ts_cols[int(idx)],
                "temporal_attribution": round(float(mag[idx]), 4),
                "last_gap_hours": round(float(tensors.delta[0, h_idx, idx]), 1),
                "observed_at_hour": bool(tensors.mask[0, h_idx, idx] > 0.5),
                "direction": "increases_risk" if c_val >= 0 else "decreases_risk",
            })
        return out


def _masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: float,
) -> torch.Tensor:
    weight = torch.where(targets > 0.5, pos_weight, 1.0) * valid_mask
    loss_el = F.binary_cross_entropy_with_logits(logits, targets, reduction="none") * weight
    return loss_el.sum() / torch.clamp(valid_mask.sum(), min=1.0)


def train_recurrent_model(
    model_type: str,
    train_tensors: SequenceCohortTensors,
    val_tensors: SequenceCohortTensors,
    stats: SequenceNormalizationStats,
    config: Optional[RecurrentTrainerConfig] = None,
) -> RecurrentWrapper:
    """Train GRU-D or Masked LSTM on padded stay tensors with AUPRC early stopping."""
    cfg = config or RecurrentTrainerConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    input_dim = len(stats.ts_cols)
    static_dim = len(stats.static_cols) + 2
    if model_type == "grud":
        model: nn.Module = GRUDClassifier(input_dim, static_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    elif model_type == "masked_lstm":
        model = MaskedLSTMClassifier(input_dim, static_dim, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    # Compute class imbalance weight strictly on valid training hours
    y_valid = train_tensors.labels[train_tensors.valid_mask > 0.5]
    pos = max(float(np.sum(y_valid == 1.0)), 1.0)
    neg = max(float(np.sum(y_valid == 0.0)), 1.0)
    pos_weight = float(min(neg / pos, cfg.max_pos_weight))

    ds = TensorDataset(
        torch.from_numpy(train_tensors.x_last),
        torch.from_numpy(train_tensors.mask),
        torch.from_numpy(train_tensors.delta),
        torch.from_numpy(train_tensors.static_seq),
        torch.from_numpy(train_tensors.labels),
        torch.from_numpy(train_tensors.valid_mask),
        torch.from_numpy(train_tensors.lengths),
    )
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.max_epochs, 1))

    y_val_flat = np.concatenate([
        val_tensors.labels[i, : int(val_tensors.lengths[i])]
        for i in range(len(val_tensors.stay_ids))
    ]).astype(np.int64)

    best_auprc = -1.0
    best_state: Dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    no_improve = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, mb, db, sb, yb, vb, lb in loader:
            # Trim batch to actual max sequence length in this minibatch for speed
            t_max = int(lb.max().item())
            xb = xb[:, :t_max]
            mb = mb[:, :t_max]
            db = db[:, :t_max]
            sb = sb[:, :t_max]
            yb = yb[:, :t_max]
            vb = vb[:, :t_max]

            optimizer.zero_grad()
            logits = model(xb, mb, db, sb)
            loss = _masked_bce_loss(logits, yb, vb, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        train_loss = total_loss / max(n_batches, 1)

        # Evaluate on validation set
        model.eval()
        val_probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(val_tensors.stay_ids), 128):
                end = min(len(val_tensors.stay_ids), start + 128)
                t_b = int(np.max(val_tensors.lengths[start:end]))
                logits_v = model(
                    torch.from_numpy(val_tensors.x_last[start:end, :t_b]),
                    torch.from_numpy(val_tensors.mask[start:end, :t_b]),
                    torch.from_numpy(val_tensors.delta[start:end, :t_b]),
                    torch.from_numpy(val_tensors.static_seq[start:end, :t_b]),
                )
                pv = torch.sigmoid(logits_v).cpu().numpy()
                for j in range(end - start):
                    L = int(val_tensors.lengths[start + j])
                    val_probs_list.append(pv[j, :L])
        val_probs = np.concatenate(val_probs_list) if val_probs_list else np.empty((0,))
        if len(np.unique(y_val_flat)) > 1:
            val_auprc = float(average_precision_score(y_val_flat, val_probs))
        else:
            val_auprc = 0.0

        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_auprc": round(val_auprc, 5)})

        if val_auprc > best_auprc + 1e-4:
            best_auprc = val_auprc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    return RecurrentWrapper(
        model_type=model_type,
        stats=stats,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        state_dict=best_state,
        train_history=history,
    )
