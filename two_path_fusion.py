"""Source-conditioned fusion of base features and wavelet detail bands."""

import torch
from torch import nn
from torch.nn import functional as F

from component_blocks import HaarShrink


class BaseContextFusion(nn.Module):
    """Estimate a signed source preference from low-resolution context."""

    def __init__(self, channels=64):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(channels * 3 + 2, channels, 1),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
        )
        self.preference = nn.Conv2d(channels, channels, 1)
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, ir, vis, ir_image, vis_image):
        pooled = [F.avg_pool2d(x, 2, ceil_mode=True) for x in (ir, vis, ir_image, vis_image)]
        ir_local, vis_local, thermal, luminance = pooled
        difference = ir_local - vis_local
        context = self.context(torch.cat(
            (ir_local, vis_local, difference.abs(), thermal, luminance), dim=1
        ).contiguous())
        change = self.project(context + self.preference(context).tanh() * difference)
        change = F.interpolate(change, size=ir.shape[-2:], mode="bilinear", align_corners=False)
        return (ir + vis) + change


class BandwiseDetailFusion(nn.Module):
    """Route residual detail corrections per high band while preserving its LL band."""

    def __init__(self, channels=64, hidden=48, shared_band_gate=False):
        super().__init__()
        self.shared_band_gate = shared_band_gate
        self.context = nn.Sequential(
            nn.Conv2d(channels * 3 + 3, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(),
        )
        self.preference = nn.Conv2d(hidden, channels, 1)
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)
        self.residual_mix = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.residual_mix.weight)

    @staticmethod
    def pack(bands):
        return torch.stack(bands, dim=1).flatten(0, 1)

    def forward(self, ir, vis, ir_image, vis_image):
        n, channels, h, w = ir.shape
        pad = (0, w % 2, 0, h % 2)
        sources = (ir, vis, ir_image, vis_image)
        if pad[1] or pad[3]:
            sources = [F.pad(t.float(), pad, mode="replicate").to(t.dtype) for t in sources]
        ir_band, vis_band, thermal_band, visible_band = (
            self.pack(HaarShrink.detail_bands(t)) for t in sources
        )
        difference = ir_band - vis_band
        source_evidence = (thermal_band * visible_band).abs().sqrt()
        features = torch.cat((ir_band, vis_band, difference.abs(), thermal_band.abs(),
                              visible_band.abs(), source_evidence), dim=1)
        context = self.context(features.contiguous())
        preference = self.preference(context)
        if self.shared_band_gate:
            preference = preference.unflatten(0, (n, 3)).mean(dim=1, keepdim=True)
            preference = preference.expand(-1, 3, -1, -1, -1).flatten(0, 1)
        weighted = self.project(context) + preference.tanh() * difference
        change = self.residual_mix(weighted.contiguous())
        dx, dy, dd = change.reshape(n, 3, channels, *change.shape[-2:]).unbind(dim=1)
        residual = torch.stack((dx + dy + dd, -dx + dy - dd,
                                dx - dy - dd, -dx - dy + dd), dim=2) * 0.5
        residual = F.pixel_shuffle(residual.flatten(1, 2), 2)
        return (ir + vis) + residual[..., :h, :w].to(ir.dtype)


TWO_PATH_VARIANTS = ("base_context", "band_detail", "two_path", "two_path_shared_gate")
