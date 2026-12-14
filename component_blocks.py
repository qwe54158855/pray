"""Independent, identity-initialized adapters for fused detail features."""

import torch
from torch import nn
from torch.nn import functional as F


class CBAMBranch(nn.Module):
    """Channel-then-spatial attention adapted from Woo et al., ECCV 2018."""

    def __init__(self, channels):
        super().__init__()
        self.channel = nn.Sequential(
            nn.Conv2d(channels, channels // 16, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 16, channels, 1),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, detail, spatial_bias=None):
        avg = detail.mean(dim=(-2, -1), keepdim=True)
        peak = detail.amax(dim=(-2, -1), keepdim=True)
        selected = detail * (self.channel(avg) + self.channel(peak)).sigmoid()
        pooled = torch.cat((selected.mean(dim=1, keepdim=True),
                            selected.amax(dim=1, keepdim=True)), dim=1)
        logits = self.spatial(pooled)
        if spatial_bias is not None:
            logits = logits + spatial_bias.to(logits.dtype)
        attended = selected * logits.sigmoid()
        return detail + self.scale * (attended - detail)


class SimpleGateBranch(nn.Module):
    """Local convolution, SimpleGate and SCA from Chen et al., ECCV 2022."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Conv2d(channels, channels * 2, 1)
        self.local = nn.Conv2d(channels * 2, channels * 2, 3, padding=1,
                               groups=channels * 2)
        self.attention = nn.Conv2d(channels, channels, 1)
        self.project = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, detail):
        normalized = self.norm(detail.movedim(1, -1)).movedim(-1, 1).contiguous()
        first, second = self.local(self.expand(normalized)).chunk(2, dim=1)
        mixed = first * second
        channel = self.attention(mixed.mean(dim=(-2, -1), keepdim=True))
        return detail + self.scale * self.project(channel * mixed)


class ConvNeXtBranch(nn.Module):
    """Large-kernel depthwise block adapted from Liu et al., CVPR 2022."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )
        self.scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, detail):
        local = self.depthwise(detail).movedim(1, -1)
        refined = self.mlp(self.norm(local)).movedim(-1, 1)
        return detail + self.scale * refined


COMPONENTS = {
    "cbam": CBAMBranch,
    "simplegate": SimpleGateBranch,
    "convnext": ConvNeXtBranch,
}


class FFTDetail(nn.Module):
    """Local spectral reweighting adapted from FFTformer DFFN (CVPR 2023)."""

    def __init__(self, channels, hidden=16, size=8):
        super().__init__()
        self.size = size
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.spectral = nn.Parameter(torch.ones(hidden, 1, 1, size, size // 2 + 1))
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, detail):
        feature = self.reduce(detail)
        n, c, h, w = feature.shape
        size = self.size
        pad_h, pad_w = (-h) % size, (-w) % size
        padded = feature.float()
        if pad_h or pad_w:
            padded = F.pad(padded, (0, pad_w, 0, pad_h), mode="replicate")
        nh, nw = (h + pad_h) // size, (w + pad_w) // size
        tiles = padded.reshape(n, c, nh, size, nw, size).transpose(3, 4)
        spectrum = torch.fft.rfft2(tiles)
        filtered = torch.fft.irfft2(spectrum * self.spectral, s=(size, size))
        filtered = filtered.transpose(3, 4).reshape(n, c, nh * size, nw * size)
        return detail + self.project(filtered[..., :h, :w].to(feature.dtype))


class PromptDetail(nn.Module):
    """Input-conditioned prompt mixture adapted from PromptIR (NeurIPS 2023)."""

    def __init__(self, channels, hidden=16, prompts=5):
        super().__init__()
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.route = nn.Linear(hidden, prompts)
        self.prompts = nn.Parameter(torch.randn(prompts, hidden) * 0.02)
        self.interact = nn.Conv2d(hidden * 2, hidden, 3, padding=1)
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, detail):
        feature = self.reduce(detail)
        weights = self.route(feature.mean(dim=(-2, -1))).softmax(dim=-1)
        prompt = (weights @ self.prompts)[:, :, None, None].expand_as(feature)
        mixed = self.interact(torch.cat((feature, prompt), dim=1))
        return detail + self.project(F.gelu(mixed))


class SelectiveKernelDetail(nn.Module):
    """Spatial selection across receptive fields adapted from LSKNet (ICCV 2023)."""

    def __init__(self, channels, hidden=16):
        super().__init__()
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.small = nn.Conv2d(hidden, hidden, 5, padding=2, groups=hidden)
        self.large = nn.Conv2d(hidden, hidden, 7, padding=9, dilation=3, groups=hidden)
        self.select = nn.Conv2d(2, 2, 7, padding=3)
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, detail):
        small = self.small(self.reduce(detail))
        large = self.large(small)
        fields = torch.cat((small, large), dim=1)
        pooled = torch.cat((fields.mean(dim=1, keepdim=True),
                            fields.amax(dim=1, keepdim=True)), dim=1)
        small_weight, large_weight = self.select(pooled).sigmoid().split(1, dim=1)
        return detail + self.project(small * small_weight + large * large_weight)


class HaarShrink(nn.Module):
    """Local BayesShrink-style soft threshold on three feature detail bands."""

    def __init__(self, channels):
        super().__init__()
        self.strength = nn.Parameter(torch.zeros(1, channels, 3, 1, 1))

    @staticmethod
    def detail_bands(x):
        a = x[..., 0::2, 0::2]
        b = x[..., 0::2, 1::2]
        c = x[..., 1::2, 0::2]
        d = x[..., 1::2, 1::2]
        return (a - b + c - d) * 0.5, (a + b - c - d) * 0.5, (a - b - c + d) * 0.5

    @staticmethod
    def local_mean(x):
        return F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)

    def forward(self, detail, visible):
        h, w = detail.shape[-2:]
        pad = (0, w % 2, 0, h % 2)
        padded_detail, padded_vis = detail.float(), visible.float()
        if pad[1] or pad[3]:
            padded_detail = F.pad(padded_detail, pad, mode="replicate")
            padded_vis = F.pad(padded_vis, pad, mode="replicate")
        x, y, diagonal = self.detail_bands(padded_detail)
        vx, vy, vd = self.detail_bands(padded_vis)
        noise = self.local_mean(vd.abs())
        structure = self.local_mean((vx.abs() + vy.abs()) * 0.5)
        noise_weight = noise / (noise + structure + 1e-4)
        sigma = 1.2533 * self.local_mean(diagonal.abs()) * noise_weight
        noise_power = sigma.square()
        strength = (16 * self.strength).clamp(0, 1)
        removed = []
        for index, band in enumerate((x, y, diagonal)):
            signal = (self.local_mean(band.square()) - noise_power).clamp_min(1e-6).sqrt()
            threshold = torch.minimum(noise_power / signal, sigma)
            removed.append(-strength[:, :, index] * band.sign()
                           * torch.minimum(band.abs(), threshold))
        dx, dy, dd = removed
        # Invert the high-frequency residual with exactly zero LL contribution.
        residual = torch.stack((dx + dy + dd, -dx + dy - dd,
                                dx - dy - dd, -dx - dy + dd), dim=2) * 0.5
        residual = F.pixel_shuffle(residual.flatten(1, 2), 2)
        return detail + residual[..., :h, :w].to(detail.dtype)


class CBAMHaarDetail(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = CBAMBranch(channels)
        self.shrink = HaarShrink(channels)

    def forward(self, detail, visible, infrared):
        return self.shrink(self.attention(detail), visible)


class FrequencyCBAMDetail(CBAMBranch):
    """Condition spatial attention on source detail bands before feature selection."""

    def __init__(self, channels):
        super().__init__(channels)
        self.frequency_logits = nn.Conv2d(3, 1, 3, padding=1, bias=False)
        nn.init.zeros_(self.frequency_logits.weight)

    def source_cues(self, visible_bands, infrared_bands):
        vx, vy, vd = visible_bands
        ix, iy, _ = infrared_bands
        edge_vis = HaarShrink.local_mean((vx.abs() + vy.abs()) * 0.5)
        edge_ir = HaarShrink.local_mean((ix.abs() + iy.abs()) * 0.5)
        diagonal = HaarShrink.local_mean(vd.abs())
        return torch.cat((edge_vis / (edge_vis + 0.05),
                          edge_ir / (edge_ir + 0.05),
                          diagonal / (edge_vis + diagonal + 0.05)), dim=1)

    def forward(self, detail, visible, infrared):
        h, w = detail.shape[-2:]
        pad = (0, w % 2, 0, h % 2)
        visible, infrared = visible.float(), infrared.float()
        if pad[1] or pad[3]:
            visible = F.pad(visible, pad, mode="replicate")
            infrared = F.pad(infrared, pad, mode="replicate")
        cues = self.source_cues(HaarShrink.detail_bands(visible),
                                HaarShrink.detail_bands(infrared))
        cues = F.interpolate(cues, scale_factor=2, mode="nearest")[..., :h, :w]
        spatial_bias = 0.5 * torch.tanh(16 * self.frequency_logits(cues.contiguous()))
        return super().forward(detail, spatial_bias)


class DirectionalFrequencyCBAM(FrequencyCBAMDetail):
    """Distinguish supported visible structure from thermal-only structure and noise."""

    def source_cues(self, visible_bands, infrared_bands):
        vx, vy, vd = visible_bands
        ix, iy, _ = infrared_bands
        local = HaarShrink.local_mean
        eps = 1e-6
        visible_energy = vx.square() + vy.square()
        infrared_energy = ix.square() + iy.square()
        visible_level = (local(visible_energy) + eps).sqrt() - eps ** 0.5
        infrared_level = (local(infrared_energy) + eps).sqrt() - eps ** 0.5

        # Squared gradient direction is unchanged by an edge's contrast polarity.
        orientation_x = vx.square() - vy.square()
        orientation_y = 2 * vx * vy
        orientation_energy = local(orientation_x).square() + local(orientation_y).square()
        coherence = ((orientation_energy + eps * eps).sqrt() - eps) / (local(visible_energy) + eps)
        diagonal = local(vd.abs())
        visible_strength = visible_level / (visible_level + 0.05)
        infrared_strength = infrared_level / (infrared_level + 0.05)
        shared = local(vx * ix + vy * iy).abs() / (
            (local(visible_energy) * local(infrared_energy) + eps * eps).sqrt() + eps
        )
        corroborated = shared.clamp(0, 1) * infrared_strength
        reliable_visible = visible_strength * torch.maximum(coherence.clamp(0, 1),
                                                           corroborated)
        thermal_complement = infrared_strength * (1.0 - reliable_visible)
        visible_noise = (diagonal / (diagonal + visible_level + 0.05)
                         * (1.0 - coherence.clamp(0, 1)) * (1.0 - corroborated))
        return torch.cat((reliable_visible, thermal_complement, visible_noise), dim=1)


ADDONS = {
    "simplegate_fft": FFTDetail,
    "simplegate_prompt": PromptDetail,
    "simplegate_lsk": SelectiveKernelDetail,
    "simplegate_cbam": CBAMBranch,
    "simplegate_cbam_haar": CBAMHaarDetail,
    "simplegate_freq_cbam": FrequencyCBAMDetail,
    "simplegate_directional_cbam": DirectionalFrequencyCBAM,
}
