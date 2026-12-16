import torch
import torch.nn as nn
import torch.nn.functional as F


EPS = 1e-8


def complex_abs_2ch(value):
    return torch.sqrt(value[..., 0].square() + value[..., 1].square() + EPS)


def safe_unit_complex(real, imag):
    norm = torch.sqrt(real.square() + imag.square() + EPS)
    return torch.stack([real / norm, imag / norm], dim=-1)


def complex_mul_2ch(a, b):
    real = a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1]
    imag = a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]
    return torch.stack([real, imag], dim=-1)


class EpsEncoder(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(inplace=True),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Sequential(nn.Flatten(), nn.Linear(128, latent_dim), nn.SiLU(inplace=True))

    def forward(self, eps):
        return self.proj(self.net(eps))


class TPhaseCalibrationHead(nn.Module):
    """Predict exp(i * delta_phi) for PMCF T phase calibration.

    This architecture intentionally mirrors PMCF-Net/train_t_phase_calibration_head.py
    so the standalone trained checkpoints can be loaded directly in e2e runs.
    """

    def __init__(self, latent_dim=128, hidden_dim=192):
        super().__init__()
        self.encoder = EpsEncoder(latent_dim=latent_dim)
        per_wave_dim = latent_dim + 1 + 6
        self.head = nn.Sequential(
            nn.Linear(per_wave_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, eps, t_pred, lambda_norm):
        batch_size, num_waves, _ = t_pred.shape
        latent = self.encoder(eps).unsqueeze(1).expand(-1, num_waves, -1)
        t_abs = complex_abs_2ch(t_pred).unsqueeze(-1)
        t_log_abs = torch.log10(t_abs + EPS)
        t_unit = safe_unit_complex(t_pred[..., 0], t_pred[..., 1])
        wave_features = torch.cat([t_pred, t_abs, t_log_abs, t_unit], dim=-1)
        features = torch.cat([latent, lambda_norm, wave_features], dim=-1)
        unit = self.head(features.reshape(batch_size * num_waves, -1)).reshape(batch_size, num_waves, 2)
        return F.normalize(unit, dim=-1, eps=EPS)


def load_t_phase_calibration_head(checkpoint_path, map_location='cpu'):
    checkpoint = torch.load(str(checkpoint_path), map_location=map_location, weights_only=True)
    args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    model = TPhaseCalibrationHead(
        latent_dim=int(args.get('latent_dim', 128)),
        hidden_dim=int(args.get('hidden_dim', 192)),
    )
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
