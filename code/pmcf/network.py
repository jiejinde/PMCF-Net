"""Wavelength-conditioned PMCF-Net and its physics residual block."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

WAVELENGTH_MIN_NM = 450.0
WAVELENGTH_MAX_NM = 630.0
WAVELENGTH_STEP_NM = 20.0
WAVELENGTHS_NM = torch.arange(
    WAVELENGTH_MIN_NM,
    WAVELENGTH_MAX_NM + 0.5 * WAVELENGTH_STEP_NM,
    WAVELENGTH_STEP_NM,
    dtype=torch.float32
)


class FourierEncoding(nn.Module):
    """Encode continuous and discrete wavelength features."""

    def __init__(self, num_frequencies=6, num_rbf_centers=10):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.num_rbf_centers = num_rbf_centers
        harmonic_frequencies = torch.arange(num_frequencies, dtype=torch.float32) + 0.5
        self.register_buffer('harmonic_frequencies', harmonic_frequencies)
        rbf_centers = torch.linspace(0.0, 1.0, num_rbf_centers, dtype=torch.float32)
        self.register_buffer('rbf_centers', rbf_centers)
        if num_rbf_centers > 1:
            spacing = float(rbf_centers[1] - rbf_centers[0])
        else:
            spacing = 1.0
        self.rbf_gamma = 2.0 / max(spacing ** 2, 1e-6)
        self.output_dim = 5 + 2 * num_frequencies + 2 * num_rbf_centers

    def forward(self, x):
        """
        Args:
            x: [B, 1]
        Returns:
            encoded: [B, output_dim]
        """
        x = x.clamp(0.0, 1.0)
        x_centered = 2.0 * x - 1.0

        polynomial = torch.cat([
            x,
            1.0 - x,
            x_centered,
            x * (1.0 - x),
            x_centered ** 2
        ], dim=-1)

        harmonic_phase = 2 * np.pi * x * self.harmonic_frequencies[None, :]
        harmonics = torch.cat([
            torch.sin(harmonic_phase),
            torch.cos(harmonic_phase)
        ], dim=-1)

        rbf_delta = x - self.rbf_centers[None, :]
        rbf = torch.exp(-self.rbf_gamma * (rbf_delta ** 2))

        wave_idx = torch.clamp(
            torch.round(x[:, 0] * (self.num_rbf_centers - 1)).long(),
            0,
            self.num_rbf_centers - 1
        )
        one_hot = F.one_hot(wave_idx, num_classes=self.num_rbf_centers).to(dtype=x.dtype)

        encoded = torch.cat([polynomial, harmonics, rbf, one_hot], dim=-1)
        return encoded


def channels_to_complex(field):
    """Convert a 2-channel field [real, imag] to a complex tensor."""
    return field[:, 0] + 1j * field[:, 1]


def complex_to_channels(field_complex):
    """Convert a complex tensor to a 2-channel field [real, imag]."""
    return torch.stack([field_complex.real, field_complex.imag], dim=1)


def init_small_linear(layer, std=1e-3):
    nn.init.normal_(layer.weight, mean=0.0, std=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def apply_film_2d(x, gamma, beta):
    return (1.0 + gamma) * x + beta


def lambda_norm_to_wave_idx(lambda_norm, num_wavelengths):
    return torch.clamp(
        torch.round(lambda_norm[:, 0] * (num_wavelengths - 1)).long(),
        0,
        num_wavelengths - 1
    )


class DoubleConv(nn.Module):
    """(Conv2d -> GroupNorm -> GELU) × 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downsample by max pooling, then apply two convolutions."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsample and concatenate the matching encoder features."""

    def __init__(self, in_channels, out_channels, skip_channels=None):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        # skip_channels: channels from skip connection (x2)
        # in_channels // 2: channels from upsampled x1
        if skip_channels is None:
            skip_channels = in_channels // 2
        concat_channels = skip_channels + in_channels // 2
        self.conv = DoubleConv(concat_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)  # [B, in_channels//2, H, W]
        # x2 is from skip connection
        x = torch.cat([x2, x1], dim=1)  # [B, skip_channels + in_channels//2, H, W]
        return self.conv(x)


class StableFiLMMode(nn.Module):
    """
    FiLM with an identity-friendly near-zero initialization.
    The last layer stays very small so the modulation starts close to neutral
    while still allowing gradients to flow through the conditioning branch.
    """

    def __init__(self, in_dim, out_channels):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 32)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(32, 2 * out_channels)
        nn.init.kaiming_normal_(self.fc1.weight, mode='fan_in', nonlinearity='relu')
        nn.init.constant_(self.fc1.bias, 0)
        init_small_linear(self.fc2)

    def forward(self, x):
        params = self.fc2(self.act(self.fc1(x)))
        gamma, beta = torch.chunk(params, 2, dim=-1)
        return gamma[:, :, None, None], beta[:, :, None, None]


class RCWAModalProjection(nn.Module):
    """
    Project feature maps onto a finite set of RCWA Fourier modes.
    """

    def __init__(self, H, W, order=10):
        super().__init__()
        self.H = H
        self.W = W

        # Keep the central square of (2*order+1)^2 Fourier components.
        rcwa_mask = torch.zeros(H, W, dtype=torch.bool)
        center_h, center_w = H // 2, W // 2
        rcwa_mask[center_h - order:center_h + order + 1,
                  center_w - order:center_w + order + 1] = True
        self.register_buffer('rcwa_mask', rcwa_mask)

    def forward(self, x):
        """
        Args:
            x: [B, C, H, W]
        Returns:
            projected: [B, C, H, W]
        """
        # FFT
        x_fft = torch.fft.fft2(x)

        x_fft_shifted = torch.fft.fftshift(x_fft, dim=(-2, -1))

        x_fft_masked = x_fft_shifted * self.rcwa_mask[None, None, :, :]

        x_fft_unshifted = torch.fft.ifftshift(x_fft_masked, dim=(-2, -1))

        x_projected = torch.fft.ifft2(x_fft_unshifted).real

        return x_projected


class PhysicsResidualBlock(nn.Module):
    """
    Tuned physics residual block.
    Starts close to identity and only injects a bounded correction.
    """

    def __init__(self, H=64, W=64, period=350e-9):
        super().__init__()
        self.H = H
        self.W = W
        self.period = period
        self.eps_bg = 1.0
        self.max_delta = 0.05

        n_sin = torch.tensor([
            2.050, 2.043, 2.0368, 2.0315, 2.0271,
            2.0232, 2.0195, 2.0160, 2.0135, 2.0107
        ], dtype=torch.float32)
        self.register_buffer('n_sin', n_sin)

        wavelengths_nm = torch.arange(450, 631, 20, dtype=torch.float32)
        self.register_buffer('wavelengths_nm', wavelengths_nm)

        dx = period / H
        kx = torch.fft.fftfreq(H, dx) * 2 * np.pi
        ky = torch.fft.fftfreq(W, dx) * 2 * np.pi
        kx, ky = torch.meshgrid(kx, ky, indexing='ij')
        self.register_buffer('K2', kx ** 2 + ky ** 2)

        order = 10
        rcwa_mask = torch.zeros(H, W, dtype=torch.float32)
        center_h, center_w = H // 2, W // 2
        for i in range(-order, order + 1):
            for j in range(-order, order + 1):
                rcwa_mask[(center_h + i) % H, (center_w + j) % W] = 1.0
        self.register_buffer('rcwa_mask', rcwa_mask)

        self.correction_net = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 2, kernel_size=3, padding=1)
        )

    def forward(self, E0, eps_structure, lambda_norm, correction_scale=1.0):
        E0_complex = channels_to_complex(E0)

        lambda_phys = lambda_norm[:, 0] * (630e-9 - 450e-9) + 450e-9
        lambda_phys_nm = lambda_phys * 1e9

        lambda_diff = torch.abs(lambda_phys_nm.unsqueeze(1) - self.wavelengths_nm.unsqueeze(0))
        wave_idx = torch.argmin(lambda_diff, dim=1)

        n = self.n_sin[wave_idx]
        eps_material = n ** 2

        eps_material_expanded = eps_material[:, None, None]
        eps_structure_squeezed = eps_structure[:, 0, :, :]
        eps_total = self.eps_bg + eps_structure_squeezed * (eps_material_expanded - self.eps_bg)

        k0 = 2 * np.pi / lambda_phys
        k0_sq = k0 ** 2
        K2_expanded = self.K2[None, :, :]
        k0_sq_expanded = k0_sq[:, None, None]

        E_k = torch.fft.fft2(E0_complex)
        epsE_k = torch.fft.fft2(eps_total * E0_complex)

        residual_k_corr = (-K2_expanded * E_k + k0_sq_expanded * epsE_k)
        residual_k_corr = residual_k_corr / (K2_expanded + k0_sq_expanded + 1e-6)

        residual_k_shifted = torch.fft.fftshift(residual_k_corr, dim=(-2, -1))
        residual_k_masked = residual_k_shifted * self.rcwa_mask[None, :, :]
        residual_k_unshifted = torch.fft.ifftshift(residual_k_masked, dim=(-2, -1))

        correction_field = torch.fft.ifft2(residual_k_unshifted)
        correction_input = complex_to_channels(correction_field)
        correction_rms = torch.sqrt(torch.mean(correction_input ** 2, dim=(1, 2, 3), keepdim=True) + 1e-8)
        correction_input = correction_input / correction_rms

        delta_E = self.correction_net(correction_input)
        delta_E = torch.tanh(delta_E) * (self.max_delta * correction_scale)
        E_pred = E0 + delta_E

        E_pred_complex = channels_to_complex(E_pred)
        E_k_p = torch.fft.fft2(E_pred_complex)
        epsE_k_p = torch.fft.fft2(eps_total * E_pred_complex)

        residual_k = (-K2_expanded * E_k_p + k0_sq_expanded * epsE_k_p)
        residual_k_tensor = complex_to_channels(residual_k)

        residual_k_filtered = residual_k * self.rcwa_mask[None, :, :]
        residual_spatial_complex = torch.fft.ifft2(residual_k_filtered)
        residual_spatial = complex_to_channels(residual_spatial_complex)

        return E_pred, residual_k_tensor, k0_sq_expanded, eps_total, residual_spatial


class PMCFNet(nn.Module):
    """
    Tuned PMCF-Net:
    1. Continuous + discrete wavelength conditioning
    2. Wavelength-conditioned FiLM modulation and RCWA projection gate
    3. Keep the original old-script physics correction block unchanged
    """

    def __init__(self, H=64, W=64):
        super().__init__()
        self.H = H
        self.W = W
        self.register_buffer('wavelengths_nm', WAVELENGTHS_NM.clone())

        self.fourier_encoding = FourierEncoding(num_frequencies=6)
        fourier_dim = self.fourier_encoding.output_dim
        self.wavelength_embedding = nn.Embedding(self.wavelengths_nm.numel(), 32)
        self.trunk_mlp = nn.Sequential(
            nn.Linear(fourier_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 64)
        )
        self.cond_dim = 96
        self.cond_mlp = nn.Sequential(
            nn.Linear(64 + 32 + 3, self.cond_dim),
            nn.GELU(),
            nn.Linear(self.cond_dim, self.cond_dim),
            nn.GELU(),
            nn.Linear(self.cond_dim, self.cond_dim)
        )

        self.film_enc1 = StableFiLMMode(self.cond_dim, 32)
        self.film_enc2 = StableFiLMMode(self.cond_dim, 64)
        self.film_enc3 = StableFiLMMode(self.cond_dim, 128)
        self.film_enc4 = StableFiLMMode(self.cond_dim, 256)
        self.film_dec1 = StableFiLMMode(self.cond_dim, 128)
        self.film_dec2 = StableFiLMMode(self.cond_dim, 64)
        self.film_dec3 = StableFiLMMode(self.cond_dim, 32)

        self.inc = DoubleConv(1, 32)
        self.down1 = Down(32, 64)
        self.down2 = Down(64, 128)
        self.down3 = Down(128, 256)
        self.down4 = Down(256, 256)

        self.rcwa_projection = RCWAModalProjection(H=8, W=8, order=2)
        self.rcwa_projection_logit = nn.Parameter(torch.tensor(-6.0))
        self.projection_gate_head = nn.Linear(self.cond_dim, 1)

        self.up1 = Up(256, 128, skip_channels=256)
        self.up2 = Up(128, 64, skip_channels=128)
        self.up3 = Up(64, 32, skip_channels=64)
        self.up4 = Up(32, 32, skip_channels=32)
        self.outc = nn.Conv2d(32, 2, kernel_size=1)

        self.physics_residual = PhysicsResidualBlock(H=H, W=W)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        film_layers = [
            self.film_enc1, self.film_enc2, self.film_enc3, self.film_enc4,
            self.film_dec1, self.film_dec2, self.film_dec3
        ]
        for film in film_layers:
            init_small_linear(film.fc2)

        nn.init.normal_(self.wavelength_embedding.weight, mean=0.0, std=0.02)
        init_small_linear(self.projection_gate_head)
        nn.init.zeros_(self.physics_residual.correction_net[-1].weight)
        nn.init.zeros_(self.physics_residual.correction_net[-1].bias)

    def apply_film(self, x, gamma, beta):
        return apply_film_2d(x, gamma, beta)

    def build_wavelength_condition(self, lambda_norm):
        trunk_features = self.trunk_mlp(self.fourier_encoding(lambda_norm))
        wave_idx = lambda_norm_to_wave_idx(lambda_norm, self.wavelengths_nm.numel())
        wave_embedding = self.wavelength_embedding(wave_idx)
        lambda_centered = 2.0 * lambda_norm - 1.0
        scalar_features = torch.cat([lambda_norm, 1.0 - lambda_norm, lambda_centered], dim=-1)
        cond_input = torch.cat([trunk_features, wave_embedding, scalar_features], dim=-1)
        return self.cond_mlp(cond_input)

    def forward(self, eps, lambda_norm, correction_scale=1.0):
        cond_features = self.build_wavelength_condition(lambda_norm)

        gamma1, beta1 = self.film_enc1(cond_features)
        gamma2, beta2 = self.film_enc2(cond_features)
        gamma3, beta3 = self.film_enc3(cond_features)
        gamma4, beta4 = self.film_enc4(cond_features)
        gamma_d1, beta_d1 = self.film_dec1(cond_features)
        gamma_d2, beta_d2 = self.film_dec2(cond_features)
        gamma_d3, beta_d3 = self.film_dec3(cond_features)

        x1 = self.apply_film(self.inc(eps), gamma1, beta1)
        x2 = self.apply_film(self.down1(x1), gamma2, beta2)
        x3 = self.apply_film(self.down2(x2), gamma3, beta3)
        x4 = self.apply_film(self.down3(x3), gamma4, beta4)

        projection_gate = torch.sigmoid(
            self.rcwa_projection_logit + self.projection_gate_head(cond_features)
        )[:, :, None, None]
        x4_projected = self.rcwa_projection(x4)
        x4 = x4 + projection_gate * (x4_projected - x4)

        x5 = self.down4(x4)

        x = self.apply_film(self.up1(x5, x4), gamma_d1, beta_d1)
        x = self.apply_film(self.up2(x, x3), gamma_d2, beta_d2)
        x = self.apply_film(self.up3(x, x2), gamma_d3, beta_d3)
        x = self.up4(x, x1)

        E0 = self.outc(x)
        E_pred, residual_k, k0_sq, eps_total, residual_spatial = self.physics_residual(
            E0, eps, lambda_norm, correction_scale=correction_scale
        )
        return E0, E_pred, residual_k, k0_sq, eps_total, residual_spatial
