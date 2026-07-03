
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .fusion_models import MultimodalFusionModel
from .multimodal_dataset import ECGMultiModalDataset, multimodal_collate_fn

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False



class _ImageEncoderForGradCAM(nn.Module):

    def __init__(self, encoder):
        super().__init__()
        self.backbone = encoder.backbone
        self.dropout = encoder.dropout
        self.aux_head = encoder.aux_head

    def forward(self, x):
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.mean(dim=[-2, -1])
        return self.aux_head(self.dropout(features))


class _FusionModelForGradCAM(nn.Module):

    def __init__(self, model, view_name, fixed_embeddings):
        super().__init__()
        self.model = model
        self.view_name = view_name
        self.image_views = list(model.image_views)
        self.use_signal = bool(model.use_signal)
        self.fixed = fixed_embeddings
        enc_key = "shared" if "shared" in model.image_encoders else view_name
        self.encoder = model.image_encoders[enc_key]
        self.backbone = self.encoder.backbone
        self.fusion_head = model.fusion_head

    def forward(self, x):
        feats = self.encoder.backbone(x)
        if feats.dim() > 2:
            feats = feats.mean(dim=[-2, -1])
        b = x.shape[0]
        target_key = f"view_{self.view_name}"

        parts = []
        for key, emb in self.fixed.items():
            if key == target_key:
                parts.append(feats)
            else:
                parts.append(emb.expand(b, -1) if emb.shape[0] != b else emb)
        return self.fusion_head(torch.cat(parts, dim=-1))


def _get_target_layer(backbone, backbone_name: str):
    if "efficientnet" in backbone_name:
        return [backbone.features[-1]]
    elif "resnet" in backbone_name or "regnet" in backbone_name:
        if hasattr(backbone, "layer4"):
            return [backbone.layer4[-1]]
        children = list(backbone.children())
        for child in reversed(children):
            if isinstance(child, nn.Sequential) and len(list(child.children())) > 0:
                return [list(child.children())[-1]]
    elif "densenet" in backbone_name:
        return [backbone.features[-1]]
    elif "convnext" in backbone_name:
        if hasattr(backbone, "stages"):
            return [backbone.stages[-1]]
        elif hasattr(backbone, "features"):
            return [backbone.features[-1]]

    children = list(backbone.children())
    for child in reversed(children):
        if sum(1 for _ in child.parameters()) > 0:
            return [child]
    return []



class MultimodalExplainability:

    def __init__(
        self,
        model: MultimodalFusionModel,
        config_or_backbone_name: str = "efficientnet_b4",
        device: torch.device = None,
    ):
        self.model = model
        self.backbone_name = config_or_backbone_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()


    @torch.no_grad()
    def get_branch_contributions(
        self, dataloader, max_samples: int = 200,
    ) -> Dict[str, np.ndarray]:
        all_contributions = {}
        all_labels = []
        all_ids = []
        n = 0

        for batch in dataloader:
            batch = self._move_to_device(batch)
            output = self.model(batch)

            labels = batch["label"].cpu().numpy()
            all_labels.extend(labels)
            all_ids.extend(batch["sample_id"])

            for name, aux in output["aux_logits"].items():
                probs = torch.sigmoid(aux.squeeze(-1)).cpu().numpy()
                if name not in all_contributions:
                    all_contributions[name] = []
                all_contributions[name].extend(probs)

            final_probs = torch.sigmoid(output["logit"].squeeze(-1)).cpu().numpy()
            if "final" not in all_contributions:
                all_contributions["final"] = []
            all_contributions["final"].extend(final_probs)

            n += len(labels)
            if n >= max_samples:
                break

        result = {k: np.array(v[:max_samples]) for k, v in all_contributions.items()}
        result["labels"] = np.array(all_labels[:max_samples])
        result["ids"] = np.array(all_ids[:max_samples], dtype=object)
        return result

    def plot_branch_contributions(
        self, contributions: Dict[str, np.ndarray], output_path: str,
    ):
        labels = contributions.pop("labels")
        branch_names = sorted(k for k in contributions if k != "ids")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, cls_label, title in [(axes[0], 0, "Negative (label=0)"),
                                      (axes[1], 1, "Positive (label=1)")]:
            mask = labels == cls_label
            data = [contributions[name][mask] for name in branch_names]
            ax.boxplot(data, labels=branch_names)
            ax.set_title(title)
            ax.set_ylabel("Predicted Probability")
            ax.tick_params(axis='x', rotation=30)
            ax.grid(True, alpha=0.3)

        contributions["labels"] = labels
        fig.suptitle("Branch Contribution Analysis")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


    def generate_gradcam_heatmap(
        self, image_tensor: torch.Tensor, view_name: str = "shared",
    ) -> Optional[np.ndarray]:
        if not GRADCAM_AVAILABLE:
            return None

        encoder_key = view_name if view_name in self.model.image_encoders else "shared"
        encoder = self.model.image_encoders[encoder_key]

        wrapper = _ImageEncoderForGradCAM(encoder).to(self.device).eval()
        target_layers = _get_target_layer(wrapper.backbone, self.backbone_name)

        if not target_layers:
            return None

        cam = GradCAM(model=wrapper, target_layers=target_layers)
        input_tensor = image_tensor.unsqueeze(0).to(self.device)
        targets = [ClassifierOutputTarget(0)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0]

    @torch.no_grad()
    def _fixed_embeddings(self, single_batch: Dict) -> Dict[str, torch.Tensor]:
        emb = self.model(single_batch)["embeddings"]
        return {k: v.detach() for k, v in emb.items()}

    def generate_fused_gradcam_heatmap(
        self, single_batch: Dict, view_name: str,
    ) -> Optional[np.ndarray]:
        if not GRADCAM_AVAILABLE:
            return None
        single_batch = self._move_to_device(single_batch)
        if single_batch["views"].get(view_name) is None:
            return None
        fixed = self._fixed_embeddings(single_batch)
        wrapper = _FusionModelForGradCAM(self.model, view_name, fixed).to(self.device).eval()
        target_layers = _get_target_layer(wrapper.backbone, self.backbone_name)
        if not target_layers:
            return None
        cam = GradCAM(model=wrapper, target_layers=target_layers)
        img = single_batch["views"][view_name]
        if img.dim() == 3:
            img = img.unsqueeze(0)
        grayscale_cam = cam(input_tensor=img.to(self.device),
                            targets=[ClassifierOutputTarget(0)])
        return grayscale_cam[0]

    @staticmethod
    def _slice_batch(batch: Dict, i: int) -> Dict:
        return {
            "sample_id": [batch["sample_id"][i]],
            "label": batch["label"][i:i + 1],
            "views": {k: (v[i:i + 1] if v is not None else None)
                      for k, v in batch.get("views", {}).items()},
            "signal": batch["signal"][i:i + 1] if batch.get("signal") is not None else None,
            "meta": {k: v[i:i + 1] for k, v in batch.get("meta", {}).items()},
        }

    def generate_gradcam_for_batch(
        self, dataloader, view_name: str, output_dir: str,
        n_samples: int = 50, image_path_col: str = None, use_fused: bool = False,
    ) -> List[np.ndarray]:
        if not GRADCAM_AVAILABLE:
            print("Grad-CAM not available. Install: pip install grad-cam")
            return []

        out_dir = Path(output_dir)
        masks_dir = out_dir / "masks"
        out_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)

        collected_masks = []
        count = 0

        for batch in dataloader:
            views = batch.get("views", {})
            if view_name not in views or views[view_name] is None:
                continue

            images = views[view_name]
            sample_ids = batch["sample_id"]

            for i in range(images.shape[0]):
                if count >= n_samples:
                    break

                if use_fused:
                    heatmap = self.generate_fused_gradcam_heatmap(
                        self._slice_batch(batch, i), view_name)
                else:
                    heatmap = self.generate_gradcam_heatmap(images[i], view_name)
                if heatmap is None:
                    continue

                sid = sample_ids[i]

                np.save(str(masks_dir / f"{sid}_mask.npy"), heatmap)
                collected_masks.append(heatmap)

                img_np = images[i].permute(1, 2, 0).numpy()
                img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
                overlay = show_cam_on_image(img_np, heatmap, use_rgb=True)

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))
                axes[0].imshow(img_np)
                axes[0].set_title("Original")
                axes[0].axis("off")
                axes[1].imshow(heatmap, cmap="jet")
                axes[1].set_title("Grad-CAM")
                axes[1].axis("off")
                axes[2].imshow(overlay)
                axes[2].set_title("Overlay")
                axes[2].axis("off")
                fig.suptitle(f"{sid} - {view_name}")
                fig.savefig(str(out_dir / f"{sid}_heatmap.png"),
                            dpi=100, bbox_inches="tight")
                plt.close(fig)
                count += 1

            if count >= n_samples:
                break

        print(f"  Generated {count} Grad-CAM heatmaps for '{view_name}' (masks saved)")
        return collected_masks


    @staticmethod
    def aggregate_masks(masks: List[np.ndarray]) -> np.ndarray:
        if not masks:
            raise ValueError("No masks to aggregate")

        ref_shape = masks[0].shape
        acc = np.zeros(ref_shape, dtype=np.float64)

        for m in masks:
            if m.shape != ref_shape:
                m = np.array(Image.fromarray(m).resize(
                    (ref_shape[1], ref_shape[0])
                ))
            acc += m.astype(np.float64)

        acc /= len(masks)
        lo, hi = acc.min(), acc.max()
        if hi - lo > 1e-8:
            acc = (acc - lo) / (hi - lo)
        return acc.astype(np.float32)

    def overlay_on_ecg(
        self, mask: np.ndarray, ecg_image_path: str, output_path: str,
        cmap: str = "jet", alpha: float = 0.7,
    ):
        original = Image.open(ecg_image_path).convert("RGBA")

        mask_resized = np.array(
            Image.fromarray(mask).resize(original.size)
        )

        pixdata = original.load()
        w, h = original.size
        for y in range(h):
            for x in range(w):
                r, g, b, a = pixdata[x, y]
                if r > 240 and g > 240 and b > 240:
                    pixdata[x, y] = (255, 255, 255, 0)
                else:
                    pixdata[x, y] = (0, 0, 0, 255)

        plt.figure(figsize=(10, 10))
        plt.imshow(mask_resized, cmap=cmap, alpha=alpha)
        plt.imshow(original)
        plt.axis("off")
        plt.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)
        plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0)
        plt.close()

    def generate_aggregated_heatmaps(
        self, dataloader, output_dir: str, n_samples: int = 50,
        original_image_dir: str = None, use_fused: bool = False,
    ):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for view_name in self.model.image_views:
            view_dir = out / f"gradcam_{view_name}"
            masks_dir = view_dir / "masks"

            masks = []
            if masks_dir.exists():
                npy_files = sorted(masks_dir.glob("*_mask.npy"))
                if npy_files:
                    masks = [np.load(str(f)) for f in npy_files]
                    print(f"  Loaded {len(masks)} existing masks for '{view_name}'")

            if len(masks) < n_samples:
                masks = self.generate_gradcam_for_batch(
                    dataloader, view_name, str(view_dir), n_samples,
                    use_fused=use_fused,
                )

            if not masks:
                print(f"  No masks for '{view_name}', skipping aggregation")
                continue

            agg = self.aggregate_masks(masks)

            np.save(str(view_dir / "aggregated_mask.npy"), agg)

            fig, ax = plt.subplots(figsize=(12, 8))
            im = ax.imshow(agg, cmap="jet")
            plt.colorbar(im, ax=ax, label="Attention (per-view proxy)")
            ax.set_title(f"Aggregated per-view proxy attention (aux head) - "
                         f"{view_name} (n={len(masks)})")
            ax.axis("off")
            fig.savefig(str(view_dir / "aggregated_heatmap.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

            if original_image_dir:
                sample_ids = []
                for f in sorted((view_dir / "masks").glob("*_mask.npy")):
                    sid = f.stem.replace("_mask", "")
                    sample_ids.append(sid)
                if sample_ids:
                    ecg_path = Path(original_image_dir) / f"{sample_ids[0]}.png"
                    if ecg_path.exists():
                        self.overlay_on_ecg(
                            agg, str(ecg_path),
                            str(view_dir / "aggregated_overlay.png"),
                        )
                        print(f"  Aggregated overlay saved for '{view_name}'")

            print(f"  Aggregated heatmap saved: {view_dir}/aggregated_heatmap.png")


    @torch.no_grad()
    def get_lead_weights(
        self, dataloader, max_samples: int = 200,
    ) -> Optional[Dict[str, np.ndarray]]:
        if self.model.signal_encoder is None or not self.model.signal_encoder.use_lead_gate:
            return None

        all_weights = []
        all_labels = []
        all_ids = []
        n = 0

        for batch in dataloader:
            batch = self._move_to_device(batch)
            if batch["signal"] is None:
                continue

            sig_out = self.model.signal_encoder(batch["signal"])
            if "lead_weights" in sig_out:
                all_weights.append(sig_out["lead_weights"].cpu().numpy())
                all_labels.extend(batch["label"].cpu().numpy())
                all_ids.extend(batch["sample_id"])
                n += batch["signal"].shape[0]

            if n >= max_samples:
                break

        if not all_weights:
            return None

        return {
            "weights": np.concatenate(all_weights)[:max_samples],
            "labels": np.array(all_labels[:max_samples]),
            "ids": np.array(all_ids[:max_samples], dtype=object),
        }

    def plot_lead_weights(
        self, lead_data: Dict[str, np.ndarray], output_path: str,
    ):
        LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
                      "V1", "V2", "V3", "V4", "V5", "V6"]

        weights = lead_data["weights"]
        labels = lead_data["labels"]

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        mean_w = weights.mean(axis=0)
        axes[0].bar(LEAD_NAMES, mean_w)
        axes[0].set_title("Aggregated Lead Weights")
        axes[0].set_ylabel("Mean Weight")
        axes[0].grid(True, alpha=0.3)

        for ax, cls, title in [(axes[1], 0, "Negative"), (axes[2], 1, "Positive")]:
            mask = labels == cls
            if mask.sum() > 0:
                cls_weights = weights[mask]
                ax.boxplot(cls_weights, labels=LEAD_NAMES)
                ax.set_title(f"{title} (n={mask.sum()})")
                ax.set_ylabel("Weight")
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3)

        fig.suptitle("LeadGate Attention Weights")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


    def _move_to_device(self, batch: Dict) -> Dict:
        batch["label"] = batch["label"].to(self.device)
        for k, v in batch["views"].items():
            if v is not None:
                batch["views"][k] = v.to(self.device)
        if batch["signal"] is not None:
            batch["signal"] = batch["signal"].to(self.device)
        for k, v in batch["meta"].items():
            batch["meta"][k] = v.to(self.device)
        return batch


    LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
                  "V1", "V2", "V3", "V4", "V5", "V6"]

    @staticmethod
    def compute_per_lead_attention(mask: np.ndarray, n_leads: int = 12) -> np.ndarray:
        h = mask.shape[0]
        strip_h = h / n_leads
        scores = []
        for i in range(n_leads):
            y0 = int(i * strip_h)
            y1 = int((i + 1) * strip_h)
            scores.append(float(mask[y0:y1, :].mean()))
        return np.array(scores, dtype=np.float32)

    def plot_per_lead_attention(
        self, masks: List[np.ndarray], labels: np.ndarray, output_path: str,
    ):
        lead_names = self.LEAD_NAMES
        all_scores = np.array([self.compute_per_lead_attention(m) for m in masks])

        colors = ["#3b82f6"] * 6 + ["#ef4444"] * 6

        fig, axes = plt.subplots(1, 3, figsize=(20, 5))

        mean_all = all_scores.mean(axis=0)
        axes[0].bar(lead_names, mean_all, color=colors)
        axes[0].set_title(f"All Samples (n={len(masks)})")
        axes[0].set_ylabel("Mean Grad-CAM Attention")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].grid(axis="y", alpha=0.3)

        for ax, cls, title in [(axes[1], 0, "Negative"), (axes[2], 1, "Positive")]:
            m = labels == cls
            if m.sum() > 0:
                mean_cls = all_scores[m].mean(axis=0)
                ax.bar(lead_names, mean_cls, color=colors)
                ax.set_title(f"{title} (n={m.sum()})")
            ax.set_ylabel("Mean Grad-CAM Attention")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.3)

        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor="#3b82f6", label="Limb leads"),
                           Patch(facecolor="#ef4444", label="Chest leads")]
        axes[0].legend(handles=legend_elements, loc="upper right")

        fig.suptitle("Per-Lead Grad-CAM Attention Score", fontsize=14)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_class_comparison(
        self, pos_masks: List[np.ndarray], neg_masks: List[np.ndarray],
        ecg_image_path: Optional[str], output_path: str,
    ):
        agg_pos = self.aggregate_masks(pos_masks) if pos_masks else np.zeros((7, 7))
        agg_neg = self.aggregate_masks(neg_masks) if neg_masks else np.zeros((7, 7))

        target_shape = agg_pos.shape
        if agg_neg.shape != target_shape:
            agg_neg = np.array(Image.fromarray(agg_neg).resize(
                (target_shape[1], target_shape[0])))

        diff = agg_pos - agg_neg

        fig, axes = plt.subplots(1, 3, figsize=(18, 8))

        im0 = axes[0].imshow(agg_pos, cmap="jet", vmin=0, vmax=1)
        axes[0].set_title(f"Positive (n={len(pos_masks)})", fontsize=13)
        axes[0].axis("off")
        plt.colorbar(im0, ax=axes[0], fraction=0.046)

        im1 = axes[1].imshow(agg_neg, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title(f"Negative (n={len(neg_masks)})", fontsize=13)
        axes[1].axis("off")
        plt.colorbar(im1, ax=axes[1], fraction=0.046)

        vmax = max(abs(diff.min()), abs(diff.max()), 0.01)
        im2 = axes[2].imshow(diff, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[2].set_title("Difference (Pos - Neg)", fontsize=13)
        axes[2].axis("off")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, label="Red=more in Positive")

        fig.suptitle("Class-Stratified Attention Comparison", fontsize=14)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_multimodal_lead_radar(
        self, image_lead_scores: np.ndarray, signal_lead_weights: np.ndarray,
        labels: np.ndarray, output_path: str,
    ):
        lead_names = self.LEAD_NAMES
        n = len(lead_names)
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angles += angles[:1]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), subplot_kw={"projection": "polar"})

        for ax, cls, title in [(axes[0], 0, "Negative"), (axes[1], 1, "Positive")]:
            m = labels == cls
            if m.sum() == 0:
                ax.set_title(title)
                continue

            img_scores = image_lead_scores[m].mean(axis=0)
            sig_scores = signal_lead_weights[m].mean(axis=0)
            img_norm = img_scores / (img_scores.max() + 1e-8)
            sig_norm = sig_scores / (sig_scores.max() + 1e-8)

            img_vals = img_norm.tolist() + [img_norm[0]]
            sig_vals = sig_norm.tolist() + [sig_norm[0]]

            ax.plot(angles, sig_vals, "o-", color="#3b82f6", linewidth=2, label="Signal (LeadGate)")
            ax.fill(angles, sig_vals, alpha=0.15, color="#3b82f6")
            ax.plot(angles, img_vals, "s-", color="#ef4444", linewidth=2, label="Image (Grad-CAM)")
            ax.fill(angles, img_vals, alpha=0.15, color="#ef4444")

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(lead_names, fontsize=9)
            ax.set_title(f"{title} (n={m.sum()})", fontsize=12, pad=20)
            ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=8)

        fig.suptitle("Multimodal Lead Attention: Signal vs Image", fontsize=14)
        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_lead_annotated_overlay(
        self, agg_mask: np.ndarray, ecg_image_path: str, output_path: str,
    ):
        lead_names = self.LEAD_NAMES
        n_leads = len(lead_names)
        per_lead = self.compute_per_lead_attention(agg_mask, n_leads)

        original = Image.open(ecg_image_path).convert("RGB")
        img_w, img_h = original.size
        mask_resized = np.array(Image.fromarray(agg_mask).resize((img_w, img_h)))

        fig, (ax_ecg, ax_bar) = plt.subplots(
            1, 2, figsize=(14, 10), gridspec_kw={"width_ratios": [5, 1]},
        )

        ax_ecg.imshow(np.array(original))
        ax_ecg.imshow(mask_resized, cmap="jet", alpha=0.45)

        strip_h = img_h / n_leads
        for i, name in enumerate(lead_names):
            y = (i + 0.5) * strip_h
            ax_ecg.axhline(y=i * strip_h, color="white", linewidth=0.5, alpha=0.6)
            ax_ecg.text(10, y, name, fontsize=10, color="white", fontweight="bold",
                        va="center", ha="left",
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.6))
        ax_ecg.set_title("Aggregated per-view proxy attention (aux head) with lead labels")
        ax_ecg.axis("off")

        colors = ["#3b82f6"] * 6 + ["#ef4444"] * 6
        ax_bar.barh(range(n_leads), per_lead, color=colors)
        ax_bar.set_yticks(range(n_leads))
        ax_bar.set_yticklabels(lead_names)
        ax_bar.invert_yaxis()
        ax_bar.set_xlabel("Attention")
        ax_bar.set_title("Per-Lead")
        ax_bar.grid(axis="x", alpha=0.3)

        fig.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_clinical_summary(
        self, agg_mask: np.ndarray, per_lead_scores: np.ndarray,
        signal_weights: Optional[np.ndarray], contributions: Dict[str, np.ndarray],
        ecg_image_path: Optional[str], output_path: str,
    ):
        lead_names = self.LEAD_NAMES
        labels = contributions.get("labels", np.array([]))
        colors = ["#3b82f6"] * 6 + ["#ef4444"] * 6

        fig = plt.figure(figsize=(18, 14))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        ax_tl = fig.add_subplot(gs[0, 0])
        if ecg_image_path and Path(ecg_image_path).exists():
            orig = np.array(Image.open(ecg_image_path).convert("RGB"))
            mask_r = np.array(Image.fromarray(agg_mask).resize(
                (orig.shape[1], orig.shape[0])))
            ax_tl.imshow(orig)
            ax_tl.imshow(mask_r, cmap="jet", alpha=0.45)
        else:
            ax_tl.imshow(agg_mask, cmap="jet")
        ax_tl.set_title("Aggregated per-view proxy attention (aux head)", fontsize=12)
        ax_tl.axis("off")

        if signal_weights is not None and len(per_lead_scores) > 0:
            ax_tr = fig.add_subplot(gs[0, 1], projection="polar")
            n = len(lead_names)
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
            angles += angles[:1]

            img_norm = per_lead_scores / (per_lead_scores.max() + 1e-8)
            sig_norm = signal_weights / (signal_weights.max() + 1e-8)
            ax_tr.plot(angles, sig_norm.tolist() + [sig_norm[0]],
                       "o-", color="#3b82f6", linewidth=2, label="Signal")
            ax_tr.fill(angles, sig_norm.tolist() + [sig_norm[0]], alpha=0.15, color="#3b82f6")
            ax_tr.plot(angles, img_norm.tolist() + [img_norm[0]],
                       "s-", color="#ef4444", linewidth=2, label="Image")
            ax_tr.fill(angles, img_norm.tolist() + [img_norm[0]], alpha=0.15, color="#ef4444")
            ax_tr.set_xticks(angles[:-1])
            ax_tr.set_xticklabels(lead_names, fontsize=8)
            ax_tr.set_title("Lead Attention Radar", fontsize=13, pad=20)
            ax_tr.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.3, 1.1))
        else:
            ax_tr = fig.add_subplot(gs[0, 1])
            ax_tr.bar(lead_names, per_lead_scores, color=colors)
            ax_tr.set_title("Per-Lead Attention (Image)", fontsize=13)
            ax_tr.tick_params(axis="x", rotation=45)

        ax_bl = fig.add_subplot(gs[1, 0])
        ax_bl.bar(lead_names, per_lead_scores, color=colors)
        ax_bl.set_ylabel("Mean Grad-CAM Attention")
        ax_bl.set_title("Per-Lead Image Attention", fontsize=13)
        ax_bl.tick_params(axis="x", rotation=45)
        ax_bl.grid(axis="y", alpha=0.3)
        from matplotlib.patches import Patch
        ax_bl.legend(handles=[Patch(facecolor="#3b82f6", label="Limb"),
                              Patch(facecolor="#ef4444", label="Chest")],
                     loc="upper right")

        ax_br = fig.add_subplot(gs[1, 1])
        branch_names = [k for k in sorted(contributions.keys()) if k not in ("labels", "ids")]
        means = [contributions[k].mean() for k in branch_names]
        bar_colors = ["#10b981" if k == "final" else "#6b7280" for k in branch_names]
        ax_br.barh(branch_names, means, color=bar_colors)
        ax_br.set_xlabel("Mean Predicted Probability")
        ax_br.set_title("Branch Contributions", fontsize=13)
        ax_br.grid(axis="x", alpha=0.3)

        fig.suptitle("ECG Classification - Per-view Proxy Explainability Summary\n"
                     "(Grad-CAM on view auxiliary heads - a proxy, not the fused decision)",
                     fontsize=13, y=0.99)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


    def generate_full_report(
        self, dataloader, output_dir: str, n_samples: int = 50,
        original_image_dir: str = None, use_fused: bool = False,
    ):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        mode = "fused-logit (experimental)" if use_fused else "per-view aux-head proxy"
        print(f"Generating clinical explainability report... [Grad-CAM target: {mode}]")

        print("  [1/6] Branch contributions")
        contributions = self.get_branch_contributions(dataloader)
        self.plot_branch_contributions(contributions, str(out / "branch_contributions.png"))
        labels = contributions.get("labels", np.array([]))

        all_masks = []
        all_mask_ids = []
        if GRADCAM_AVAILABLE:
            print("  [2/6] Grad-CAM + aggregated heatmaps")
            self.generate_aggregated_heatmaps(
                dataloader, str(out), n_samples,
                original_image_dir=original_image_dir, use_fused=use_fused,
            )
            masks_dir = out / "gradcam_clean" / "masks"
            if masks_dir.exists():
                for f in sorted(masks_dir.glob("*_mask.npy")):
                    all_masks.append(np.load(str(f)))
                    all_mask_ids.append(f.stem[:-5] if f.stem.endswith("_mask")
                                        else f.stem.replace("_mask", ""))

        print("  [3/6] Lead weights analysis")
        lead_data = self.get_lead_weights(dataloader)
        if lead_data is not None:
            self.plot_lead_weights(lead_data, str(out / "lead_weights.png"))

        id2label = {str(i): int(l) for i, l in zip(
            contributions.get("ids", np.array([], dtype=object)),
            contributions.get("labels", np.array([])))}
        aligned = [(m, mid, id2label[str(mid)])
                   for m, mid in zip(all_masks, all_mask_ids) if str(mid) in id2label]
        if all_masks and len(aligned) < len(all_masks):
            print(f"  [align] dropped {len(all_masks) - len(aligned)} mask(s) with no "
                  f"matching label id")
        masks_aligned  = [a[0] for a in aligned]
        mask_ids_aligned = [a[1] for a in aligned]
        sample_labels  = np.array([a[2] for a in aligned])

        ecg_path = None
        if original_image_dir:
            candidates = sorted(Path(original_image_dir).glob("*.png"))
            if candidates:
                ecg_path = str(candidates[0])

        if masks_aligned:
            print("  [4/6] Per-lead attention scores")
            self.plot_per_lead_attention(masks_aligned, sample_labels,
                                        str(out / "per_lead_attention.png"))

            print("  [5/6] Class-stratified comparison")
            pos_masks = [m for m, l in zip(masks_aligned, sample_labels) if l == 1]
            neg_masks = [m for m, l in zip(masks_aligned, sample_labels) if l == 0]
            if pos_masks and neg_masks:
                self.plot_class_comparison(
                    pos_masks, neg_masks, ecg_path,
                    str(out / "class_comparison.png"),
                )

            per_lead_all = np.array([self.compute_per_lead_attention(m)
                                     for m in masks_aligned])
            agg_clean = out / "gradcam_clean" / "aggregated_mask.npy"

            if lead_data is not None:
                print("  [6/6] Multimodal lead radar + clinical summary")
                id2sig = {str(i): w for i, w in zip(lead_data["ids"], lead_data["weights"])}
                img_rows, sig_rows, lab_rows = [], [], []
                for k, mid in enumerate(mask_ids_aligned):
                    if str(mid) in id2sig:
                        img_rows.append(per_lead_all[k])
                        sig_rows.append(id2sig[str(mid)])
                        lab_rows.append(sample_labels[k])
                mean_sig = None
                if img_rows:
                    self.plot_multimodal_lead_radar(
                        np.array(img_rows), np.array(sig_rows), np.array(lab_rows),
                        str(out / "multimodal_lead_radar.png"),
                    )
                    mean_sig = np.array(sig_rows).mean(axis=0)

                if agg_clean.exists() and ecg_path:
                    agg = np.load(str(agg_clean))
                    self.plot_lead_annotated_overlay(
                        agg, ecg_path,
                        str(out / "lead_annotated_overlay.png"),
                    )

                agg_mask = np.load(str(agg_clean)) if agg_clean.exists() else (
                    self.aggregate_masks(masks_aligned))
                self.plot_clinical_summary(
                    agg_mask, per_lead_all.mean(axis=0), mean_sig, contributions,
                    ecg_path, str(out / "clinical_summary.png"),
                )
            else:
                print("  [6/6] Clinical summary (no signal branch)")
                if agg_clean.exists():
                    agg_mask = np.load(str(agg_clean))
                    self.plot_clinical_summary(
                        agg_mask, per_lead_all.mean(axis=0), None, contributions,
                        ecg_path, str(out / "clinical_summary.png"),
                    )
        else:
            print("  [4-6] Skipped (no masks available)")

        print(f"  Report saved to: {out}")
