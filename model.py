"""Hybrid ConvNeXt (local features) + Swin Transformer (global features) with feature fusion,
plus Grad-CAM on the ConvNeXt branch."""
import cv2, numpy as np, timm, torch, torch.nn as nn, torch.nn.functional as F
import config as C


class FusionNet(nn.Module):
    """arch: 'fusion' (proposed), 'convnext' or 'swin' (single-branch baselines for ablation)."""

    def __init__(self, arch="fusion", num_classes=2, pretrained=True):
        super().__init__()
        self.arch = arch
        self.convnext = timm.create_model(C.CONVNEXT_NAME, pretrained=pretrained, num_classes=0) if arch in ("fusion", "convnext") else None
        self.swin = timm.create_model(C.SWIN_NAME, pretrained=pretrained, num_classes=0) if arch in ("fusion", "swin") else None
        dim = (self.convnext.num_features if self.convnext else 0) + (self.swin.num_features if self.swin else 0)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.3), nn.Linear(dim, 512),
                                  nn.GELU(), nn.Dropout(0.2), nn.Linear(512, num_classes))
        self.feature_map = None   # ConvNeXt last feature map, kept for Grad-CAM

    def forward(self, x):
        feats = []
        if self.convnext is not None:
            fmap = self.convnext.forward_features(x)            # (B, C, H, W)  local features
            if fmap.requires_grad:
                fmap.retain_grad()
            self.feature_map = fmap
            feats.append(self.convnext.forward_head(fmap, pre_logits=True))
        if self.swin is not None:
            s = self.swin.forward_features(x)                    # global features
            feats.append(self.swin.forward_head(s, pre_logits=True))
        fused = torch.cat(feats, dim=1)                          # FEATURE FUSION
        return self.head(fused)


def gradcam(model, x, class_idx=None):
    """Returns (heatmap HxW in [0,1], class_idx, probs). Uses the ConvNeXt branch feature map."""
    model.eval()
    x = x.clone().requires_grad_(True)
    logits = model(x)
    probs = F.softmax(logits, 1)[0].detach().cpu().numpy()
    if class_idx is None:
        class_idx = int(probs.argmax())
    model.zero_grad()
    logits[0, class_idx].backward()
    fmap, grad = model.feature_map, model.feature_map.grad
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(1))[0].detach().cpu().numpy()
    cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, class_idx, probs


def overlay(gray_u8, cam, alpha=0.4):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(cv2.addWeighted(base, 1 - alpha, heat, alpha, 0), cv2.COLOR_BGR2RGB)


def locate(cam, thresh=0.6):
    """Approximate fracture location: bounding box around the hottest Grad-CAM area."""
    mask = (cam >= thresh).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    return int(x), int(y), int(w), int(h)
