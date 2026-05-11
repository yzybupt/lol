# train_eegwm_binary_probe.py
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from Dataset import EEGWorldModelDataset
from eegwm_scheme_b_hf_local import (
    EEGLeWMTransitionDataset,
    EEGWMOfficialLeWM,
    build_global_label2id,
)


try:
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        accuracy_score,
        balanced_accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        matthews_corrcoef,
    )
except ImportError as e:
    raise ImportError(
        "This script requires scikit-learn for binary metrics. "
        "Please install it first, e.g. `pip install scikit-learn`."
    ) from e


def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Frozen WorldModel + binary head probe. "
            "Load a pretrained EEG WorldModel checkpoint, freeze it, "
            "and train only a binary classifier head on z_t."
        )
    )

    # Data paths
    p.add_argument("--train-csv", type=str, required=True)
    p.add_argument("--validation-csv", type=str, required=True)
    p.add_argument("--test-csv", type=str, required=True)
    p.add_argument("--label2id", type=str, required=True)
    p.add_argument("--resume-ckpt", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)

    # Label setting
    p.add_argument(
        "--background-label",
        type=str,
        default="bckg",
        help="Label string used for background class. Default: bckg.",
    )

    # Training
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--probe-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--threshold", type=float, default=0.5)

    # BCE class imbalance handling
    p.add_argument(
        "--pos-weight",
        type=float,
        default=None,
        help=(
            "Positive class weight for BCEWithLogitsLoss. "
            "If not set and --auto-pos-weight is used, it will be computed as neg/pos from train set."
        ),
    )
    p.add_argument(
        "--auto-pos-weight",
        action="store_true",
        help="Automatically compute pos_weight = num_background / num_seizure from train set.",
    )

    # Model architecture: must match the original WorldModel checkpoint
    p.add_argument("--encoder-scale", type=str, default="tiny")
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--history-size", type=int, default=1)
    p.add_argument("--num-preds", type=int, default=1)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--predictor-depth", type=int, default=6)
    p.add_argument("--predictor-heads", type=int, default=16)
    p.add_argument("--predictor-mlp-dim", type=int, default=2048)
    p.add_argument("--predictor-dim-head", type=int, default=64)
    p.add_argument("--predictor-dropout", type=float, default=0.1)
    p.add_argument("--predictor-emb-dropout", type=float, default=0.0)
    p.add_argument("--sigreg-weight", type=float, default=0.09)
    p.add_argument("--sigreg-knots", type=int, default=17)
    p.add_argument("--sigreg-num-proj", type=int, default=1024)

    return p.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def build_datasets(args):
    label2id = build_global_label2id(args.label2id)

    train_base = EEGWorldModelDataset(
        csv_path=args.train_csv,
        label2id=label2id,
        return_metadata=True,
    )
    val_base = EEGWorldModelDataset(
        csv_path=args.validation_csv,
        label2id=label2id,
        return_metadata=True,
    )
    test_base = EEGWorldModelDataset(
        csv_path=args.test_csv,
        label2id=label2id,
        return_metadata=True,
    )

    train_ds = EEGLeWMTransitionDataset(train_base)
    val_ds = EEGLeWMTransitionDataset(val_base)
    test_ds = EEGLeWMTransitionDataset(test_base)

    return train_ds, val_ds, test_ds, label2id


def compute_binary_counts_from_transition_dataset(
    transition_ds: EEGLeWMTransitionDataset,
    background_id: int,
) -> Tuple[int, int]:
    """
    Count binary labels without triggering expensive STFT preprocessing.

    Returns:
        num_background, num_seizure
    """
    base = getattr(transition_ds, "base_dataset", None)

    if base is None:
        raise ValueError("transition_ds does not have base_dataset; cannot compute counts efficiently.")

    num_background = 0
    num_seizure = 0

    # base.index_map contains (file_idx, t), where t is current segment index.
    for file_idx, t in base.index_map:
        label_t_str = base.file_infos[file_idx]["labels"][t]
        label_id = base.label2id[label_t_str]

        if label_id == background_id:
            num_background += 1
        else:
            num_seizure += 1

    return num_background, num_seizure


class FrozenEEGWMBinaryProbe(nn.Module):
    """
    Frozen WorldModel + trainable binary classifier head.

    Important:
      - world_model is frozen.
      - world_model stays in eval mode.
      - forward only uses encoder/projector via world_model.model.encode({"pixels": pixels}).
      - cond_t is NOT fed into the WorldModel during probing.
      - cond_t is only used to construct binary_target.
    """

    def __init__(
        self,
        world_model: EEGWMOfficialLeWM,
        embed_dim: int = 192,
        background_id: int = 0,
        pos_weight: Optional[float] = None,
    ):
        super().__init__()

        self.world_model = world_model
        self.background_id = int(background_id)

        # Freeze the whole pretrained WorldModel.
        for p in self.world_model.parameters():
            p.requires_grad = False

        # Keep dropout / batch norm behavior fixed.
        self.world_model.eval()

        # Trainable binary classifier head.
        self.binary_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 1),
        )

        if pos_weight is not None:
            self.register_buffer(
                "pos_weight",
                torch.tensor([float(pos_weight)], dtype=torch.float32),
            )
        else:
            self.pos_weight = None

    def train(self, mode: bool = True):
        """
        Override train() so that calling model.train() will train only binary_head,
        while keeping world_model in eval mode.
        """
        super().train(mode)
        self.world_model.eval()
        return self

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        pixels = batch["pixels"].float()  # (B, 2, 3, 224, 224)

        # Extract fixed representations.
        # No action / cond_t is passed here, so there is no label leakage.
        with torch.no_grad():
            encoded = self.world_model.model.encode(
                {
                    "pixels": pixels,
                }
            )
            emb = encoded["emb"]  # (B, 2, embed_dim)

        # Current segment representation.
        z_t = emb[:, 0, :]  # (B, embed_dim)

        # Binary logit.
        binary_logits = self.binary_head(z_t).squeeze(-1)  # (B,)

        # 0 = background, 1 = any seizure label.
        binary_target = (
            batch["cond_t"].long() != self.background_id
        ).float()  # (B,)

        if self.pos_weight is not None:
            cls_loss = F.binary_cross_entropy_with_logits(
                binary_logits,
                binary_target,
                pos_weight=self.pos_weight.to(binary_logits.device),
            )
        else:
            cls_loss = F.binary_cross_entropy_with_logits(
                binary_logits,
                binary_target,
            )

        return {
            "loss": cls_loss,
            "cls_loss": cls_loss,
            "binary_logits": binary_logits,
            "binary_target": binary_target,
        }


def move_batch_to_device(batch: Dict, device: torch.device) -> Dict:
    for k, v in batch.items():
        if torch.is_tensor(v):
            batch[k] = v.to(device, non_blocking=True)
    return batch


@torch.no_grad()
def evaluate_binary(
    model: FrozenEEGWMBinaryProbe,
    loader: DataLoader,
    device: torch.device,
    *,
    stage: str,
    threshold: float = 0.5,
) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    n_batches = 0

    all_targets = []
    all_scores = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        out = model(batch)

        total_loss += out["loss"].item()
        n_batches += 1

        scores = torch.sigmoid(out["binary_logits"])

        all_scores.append(scores.detach().cpu())
        all_targets.append(out["binary_target"].detach().cpu())

    if n_batches == 0:
        return {
            "loss": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "recall_sensitivity": float("nan"),
            "specificity": float("nan"),
            "f1": float("nan"),
            "mcc": float("nan"),
            "auroc": float("nan"),
            "auprc": float("nan"),
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
            "fpr": float("nan"),
            "fnr": float("nan"),
        }

    y_true = torch.cat(all_targets).numpy().astype(int)
    y_score = torch.cat(all_scores).numpy()
    y_pred = (y_score >= threshold).astype(int)

    metrics: Dict[str, float] = {}
    metrics["loss"] = total_loss / n_batches

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall_sensitivity"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    metrics["mcc"] = float(matthews_corrcoef(y_true, y_pred))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics["tn"] = int(tn)
    metrics["fp"] = int(fp)
    metrics["fn"] = int(fn)
    metrics["tp"] = int(tp)

    metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    metrics["fpr"] = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
    metrics["fnr"] = float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan")

    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, y_score))
        metrics["auprc"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["auroc"] = float("nan")
        metrics["auprc"] = float("nan")

    print(
        f"[{stage}] "
        f"loss={metrics['loss']:.6f} "
        f"auc={metrics['auroc']:.4f} "
        f"ap={metrics['auprc']:.4f} "
        f"acc={metrics['accuracy']:.4f} "
        f"bal_acc={metrics['balanced_accuracy']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"sens={metrics['recall_sensitivity']:.4f} "
        f"spec={metrics['specificity']:.4f} "
        f"mcc={metrics['mcc']:.4f} "
        f"tp={tp} fp={fp} tn={tn} fn={fn}",
        flush=True,
    )

    return metrics


def build_world_model(args, label2id: Dict[str, int], device: torch.device) -> EEGWMOfficialLeWM:
    world_model = EEGWMOfficialLeWM(
        cond_num_embeddings=len(label2id),
        encoder_scale=args.encoder_scale,
        patch_size=args.patch_size,
        img_size=args.img_size,
        history_size=args.history_size,
        num_preds=args.num_preds,
        embed_dim=args.embed_dim,
        predictor_depth=args.predictor_depth,
        predictor_heads=args.predictor_heads,
        predictor_mlp_dim=args.predictor_mlp_dim,
        predictor_dim_head=args.predictor_dim_head,
        predictor_dropout=args.predictor_dropout,
        predictor_emb_dropout=args.predictor_emb_dropout,
        sigreg_weight=args.sigreg_weight,
        sigreg_knots=args.sigreg_knots,
        sigreg_num_proj=args.sigreg_num_proj,
    ).to(device)

    return world_model


def load_world_model_checkpoint(
    world_model: EEGWMOfficialLeWM,
    ckpt_path: str,
    device: torch.device,
):
    print(f"[CKPT] Loading pretrained WorldModel from: {ckpt_path}", flush=True)

    state = torch.load(ckpt_path, map_location=device)

    if isinstance(state, dict) and "model_state_dict" in state:
        model_state = state["model_state_dict"]
    else:
        model_state = state

    incompatible = world_model.load_state_dict(model_state, strict=True)

    print("[CKPT] Loaded successfully with strict=True.", flush=True)

    # In recent PyTorch versions, load_state_dict returns IncompatibleKeys.
    if hasattr(incompatible, "missing_keys") and hasattr(incompatible, "unexpected_keys"):
        print(f"[CKPT] missing_keys: {incompatible.missing_keys}", flush=True)
        print(f"[CKPT] unexpected_keys: {incompatible.unexpected_keys}", flush=True)


def count_trainable_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def main():
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"device = {device}", flush=True)

    train_ds, val_ds, test_ds, label2id = build_datasets(args)

    if args.background_label not in label2id:
        raise KeyError(
            f"background label {args.background_label!r} not found in label2id. "
            f"Available labels: {list(label2id.keys())}"
        )

    background_id = int(label2id[args.background_label])

    print(f"num labels = {len(label2id)}", flush=True)
    print(f"background_label = {args.background_label!r}", flush=True)
    print(f"background_id = {background_id}", flush=True)
    print(
        f"train samples = {len(train_ds)} | "
        f"val samples = {len(val_ds)} | "
        f"test samples = {len(test_ds)}",
        flush=True,
    )

    train_bg, train_sz = compute_binary_counts_from_transition_dataset(
        train_ds,
        background_id=background_id,
    )
    print(
        f"[TRAIN LABEL COUNTS] background={train_bg} | seizure={train_sz}",
        flush=True,
    )

    if args.auto_pos_weight:
        if train_sz <= 0:
            raise ValueError("Cannot compute pos_weight because train seizure count is 0.")
        pos_weight = train_bg / train_sz
        print(f"[BCE] auto pos_weight = background/seizure = {pos_weight:.6f}", flush=True)
    else:
        pos_weight = args.pos_weight
        print(f"[BCE] pos_weight = {pos_weight}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    # Build and load pretrained WorldModel.
    world_model = build_world_model(args, label2id, device)
    load_world_model_checkpoint(world_model, args.resume_ckpt, device)

    # Wrap frozen WorldModel with trainable binary head.
    model = FrozenEEGWMBinaryProbe(
        world_model=world_model,
        embed_dim=args.embed_dim,
        background_id=background_id,
        pos_weight=pos_weight,
    ).to(device)

    total_params, trainable_params = count_trainable_params(model)
    print(f"total params = {total_params:,}", flush=True)
    print(f"trainable params = {trainable_params:,}", flush=True)

    # Only optimize binary_head.
    optimizer = torch.optim.AdamW(
        model.binary_head.parameters(),
        lr=args.probe_lr,
        weight_decay=args.weight_decay,
    )

    # Dump config.
    config_dump = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }
    config_dump["label2id"] = label2id
    config_dump["background_id"] = background_id
    config_dump["computed_train_background_count"] = train_bg
    config_dump["computed_train_seizure_count"] = train_sz
    config_dump["effective_pos_weight"] = pos_weight

    with open(output_dir / "config_binary_probe.json", "w", encoding="utf-8") as f:
        json.dump(config_dump, f, indent=2, ensure_ascii=False)

    best_val_auprc = -float("inf")
    best_ckpt = output_dir / "best_binary_probe.pt"
    last_ckpt = output_dir / "last_binary_probe.pt"

    print(
        f"[TRAIN] Frozen WorldModel binary probe started. "
        f"epochs={args.epochs} | batch_size={args.batch_size} | "
        f"probe_lr={args.probe_lr}",
        flush=True,
    )

    train_t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.time()
        model.train()

        running_loss = 0.0
        n_batches = 0

        print(f"[TRAIN] Epoch {epoch}/{args.epochs} started...", flush=True)

        for batch_idx, batch in enumerate(train_loader):
            batch = move_batch_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)

            out = model(batch)
            loss = out["loss"]

            loss.backward()

            if args.gradient_clip is not None and args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.binary_head.parameters(),
                    args.gradient_clip,
                )

            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

            if args.log_interval > 0 and (batch_idx + 1) % args.log_interval == 0:
                print(
                    f"[TRAIN] Epoch {epoch}/{args.epochs} "
                    f"batch {batch_idx + 1}/{len(train_loader)} "
                    f"cls_loss={loss.item():.6f}",
                    flush=True,
                )

        train_loss = running_loss / max(n_batches, 1)

        val_metrics = evaluate_binary(
            model,
            val_loader,
            device,
            stage=f"VAL epoch {epoch}",
            threshold=args.threshold,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_cls_loss={train_loss:.6f} | "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_auc={val_metrics['auroc']:.4f} "
            f"val_ap={val_metrics['auprc']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} "
            f"val_sens={val_metrics['recall_sensitivity']:.4f} "
            f"val_spec={val_metrics['specificity']:.4f}",
            flush=True,
        )

        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "world_model_ckpt": args.resume_ckpt,
            "label2id": label2id,
            "background_label": args.background_label,
            "background_id": background_id,
            "args": vars(args),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
        }

        torch.save(state, last_ckpt)

        # For imbalanced binary detection, AUPRC is usually more meaningful than accuracy.
        current_val_auprc = val_metrics["auprc"]

        if current_val_auprc > best_val_auprc:
            best_val_auprc = current_val_auprc
            torch.save(state, best_ckpt)
            print(
                f"  -> saved best binary probe to {best_ckpt} "
                f"by val_auprc={best_val_auprc:.4f}",
                flush=True,
            )

        print(
            f"[TRAIN] Epoch {epoch}/{args.epochs} done. "
            f"time={time.time() - epoch_t0:.1f}s",
            flush=True,
        )

    print(
        f"[TRAIN] finished. total_time={time.time() - train_t0:.1f}s",
        flush=True,
    )

    print(f"[TEST] Loading best binary probe from: {best_ckpt}", flush=True)
    best_state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(best_state["model_state_dict"], strict=True)

    test_metrics = evaluate_binary(
        model,
        test_loader,
        device,
        stage="TEST",
        threshold=args.threshold,
    )

    print(
        f"TEST | "
        f"loss={test_metrics['loss']:.6f} "
        f"auc={test_metrics['auroc']:.4f} "
        f"ap={test_metrics['auprc']:.4f} "
        f"acc={test_metrics['accuracy']:.4f} "
        f"bal_acc={test_metrics['balanced_accuracy']:.4f} "
        f"f1={test_metrics['f1']:.4f} "
        f"sens={test_metrics['recall_sensitivity']:.4f} "
        f"spec={test_metrics['specificity']:.4f} "
        f"mcc={test_metrics['mcc']:.4f} "
        f"tp={test_metrics['tp']} "
        f"fp={test_metrics['fp']} "
        f"tn={test_metrics['tn']} "
        f"fn={test_metrics['fn']}",
        flush=True,
    )

    with open(output_dir / "test_binary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)

    # Close HDF5 files.
    train_ds.base_dataset.close()
    val_ds.base_dataset.close()
    test_ds.base_dataset.close()


if __name__ == "__main__":
    main()