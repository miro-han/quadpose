"""Lecture-grounded ResNet-18 Transfer Learning Keypoint Detector (L09 + L10 + L11):
- Backbone: Pretrained ResNet-18 (Transfer Learning, L09)
- Spatial Decoder: Lightweight FCN/U-Net upsampling to 48x48 heatmaps (L10)
- Multi-task Head: 2D Keypoint Localization (Heatmap MSE + Soft-Argmax L1) + Visibility Classification (BCE, L11)
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

from learning.track_b.synth_data import ROI_SIZE, HEATMAP_SIZE


class ResNetKeypointDetector(nn.Module):
    def __init__(self, num_keypoints=20, pretrained=True):
        super().__init__()
        self.num_keypoints = num_keypoints
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1  # 64 ch, 48x48
        self.layer2 = backbone.layer2  # 128 ch, 24x24
        self.layer3 = backbone.layer3  # 256 ch, 12x12
        self.layer4 = backbone.layer4  # 512 ch, 6x6

        # Lightweight FCN/U-Net decoder (L10)
        self.up3 = nn.Sequential(nn.Conv2d(512 + 256, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(nn.Conv2d(192 + 128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.up1 = nn.Sequential(nn.Conv2d(128 + 64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True))
        self.hm_head = nn.Conv2d(96, num_keypoints, 1)

        # Visibility classification head (L11 Multi-task)
        self.vis_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(128, num_keypoints),
        )

        # Precomputed normalized coordinate grid for differentiable soft-argmax
        ys, xs = torch.meshgrid(
            torch.linspace(0, ROI_SIZE - 1, HEATMAP_SIZE),
            torch.linspace(0, ROI_SIZE - 1, HEATMAP_SIZE),
            indexing='ij',
        )
        self.register_buffer('grid_x', xs.reshape(1, 1, -1))
        self.register_buffer('grid_y', ys.reshape(1, 1, -1))

    def forward(self, x):
        f1 = self.layer1(self.stem(x))  # 48x48
        f2 = self.layer2(f1)            # 24x24
        f3 = self.layer3(f2)            # 12x12
        f4 = self.layer4(f3)            # 6x6

        d3 = self.up3(torch.cat([F.interpolate(f4, size=f3.shape[-2:], mode='bilinear', align_corners=False), f3], dim=1))
        d2 = self.up2(torch.cat([F.interpolate(d3, size=f2.shape[-2:], mode='bilinear', align_corners=False), f2], dim=1))
        d1 = self.up1(torch.cat([F.interpolate(d2, size=f1.shape[-2:], mode='bilinear', align_corners=False), f1], dim=1))
        hm_logits = self.hm_head(d1)  # (B, K, 48, 48)

        # Differentiable soft-argmax coordinates in ROI pixel space [0, ROI_SIZE)
        b, k, h, w = hm_logits.shape
        prob = F.softmax(hm_logits.reshape(b, k, -1), dim=-1)
        pred_x = (prob * self.grid_x).sum(dim=-1)
        pred_y = (prob * self.grid_y).sum(dim=-1)
        coords = torch.stack([pred_x, pred_y], dim=-1)  # (B, K, 2)
        vis_logits = self.vis_head(f4)                  # (B, K)
        return coords, vis_logits, hm_logits


def make_target_heatmaps(uv_roi, vis_roi, sigma=1.6):
    """Create normalized 2D Gaussian spatial distributions (B, K, 48*48) for KL/CE heatmap supervision."""
    device = uv_roi.device
    b, k, _ = uv_roi.shape
    scale = (HEATMAP_SIZE - 1) / float(ROI_SIZE - 1)
    cx = (uv_roi[..., 0] * scale).reshape(b, k, 1, 1)
    cy = (uv_roi[..., 1] * scale).reshape(b, k, 1, 1)
    ys = torch.arange(HEATMAP_SIZE, device=device, dtype=torch.float32).reshape(1, 1, HEATMAP_SIZE, 1)
    xs = torch.arange(HEATMAP_SIZE, device=device, dtype=torch.float32).reshape(1, 1, 1, HEATMAP_SIZE)
    dist2 = (xs - cx) ** 2 + (ys - cy) ** 2
    hm = torch.exp(-dist2 / (2.0 * sigma * sigma)).reshape(b, k, -1)
    hm = hm / (hm.sum(dim=-1, keepdim=True) + 1e-8)
    return hm


def keypoint_loss(coords, vis_logits, hm_logits, target_uv, target_vis):
    """Aligned Multi-task loss:
    - Spatial Cross-Entropy on softmax(hm_logits) for visible keypoints (aligned with soft-argmax!)
    - Smooth-L1 coordinate localization loss on visible keypoints
    - Binary Cross-Entropy for keypoint visibility classification
    """
    vis_mask = target_vis > 0.5
    b, k, _, _ = hm_logits.shape
    if vis_mask.any():
        loc_loss = F.smooth_l1_loss(coords[vis_mask] / ROI_SIZE, target_uv[vis_mask] / ROI_SIZE, beta=0.02)
        target_dist = make_target_heatmaps(target_uv, target_vis)
        log_prob = F.log_softmax(hm_logits.reshape(b, k, -1), dim=-1)
        hm_ce = -(target_dist * log_prob).sum(dim=-1)
        hm_loss = hm_ce[vis_mask].mean()
    else:
        loc_loss = coords.sum() * 0.0
        hm_loss = hm_logits.sum() * 0.0
    vis_loss = F.binary_cross_entropy_with_logits(vis_logits, target_vis)
    return 10.0 * loc_loss + 0.5 * hm_loss + 1.0 * vis_loss, {
        'loc': float(loc_loss.detach()),
        'hm': float(hm_loss.detach()),
        'vis': float(vis_loss.detach()),
    }


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def preprocess_bgr_batch(crops_bgr):
    """Convert (N, H, W, 3) uint8 BGR numpy array to normalized float32 RGB tensor."""
    rgb = crops_bgr[..., ::-1].astype(np.float32) / 255.0
    x = np.transpose(rgb, (0, 3, 1, 2))
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x)


@torch.no_grad()
def predict_roi_keypoints(model, crop_bgr, meta, device, vis_thresh=0.5):
    """Run single ROI inference and map predicted keypoints back to full image coordinates."""
    rx0, ry0, sx, sy = meta
    x = preprocess_bgr_batch(crop_bgr[None]).to(device)
    coords, vis_logits, _ = model(x)
    uv_roi = coords[0].cpu().numpy()
    vis_prob = torch.sigmoid(vis_logits[0]).cpu().numpy()
    uv_full = np.empty_like(uv_roi, dtype=np.float64)
    uv_full[:, 0] = rx0 + uv_roi[:, 0] / sx
    uv_full[:, 1] = ry0 + uv_roi[:, 1] / sy
    return uv_full, vis_prob >= vis_thresh, vis_prob.astype(np.float64)
