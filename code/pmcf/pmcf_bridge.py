import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from runtime import WEIGHTS
from . import network as pmcf_base
from .structure_renderer import BatchedYuanZhuStructureRenderer
from .t_phase_calibration import complex_mul_2ch, load_t_phase_calibration_head

DEFAULT_PMCF_WEIGHT = WEIGHTS / 'pmcf_net.pth'
DEFAULT_T_PHASE_CALIBRATION_WEIGHT = WEIGHTS / 'phase_head.pth'


class StructuralPMCFModulator(nn.Module):
    """Structure latents -> eps -> frozen PMCF-Net -> complex modulation T.

    PMCF-Net is in eval mode and its weights are frozen, but the forward pass is
    differentiable with respect to structure_latents. Do not use torch.no_grad()
    around this module during training if structure updates are desired.
    """

    def __init__(
        self,
        cell_side=44,
        wavelengths_nm=None,
        pmcf_weight_path=None,
        pmcf_chunk_size=128,
        pmcf_checkpoint=False,
        projection='mean',
        transmission_scale=1.0,
        use_t_phase_calibration=False,
        t_phase_calibration_weight_path=None,
        t_phase_calibration_chunk_size=1024,
        init_seed=20260425,
        device='cpu',
    ):
        super().__init__()
        self.cell_side = int(cell_side)
        self.num_cells = self.cell_side * self.cell_side
        self.pmcf_chunk_size = int(pmcf_chunk_size)
        self.pmcf_checkpoint = bool(pmcf_checkpoint)
        self.projection = projection
        self.pmcf_weight_path = str(pmcf_weight_path or DEFAULT_PMCF_WEIGHT)
        self.use_t_phase_calibration = bool(use_t_phase_calibration)
        self.t_phase_calibration_weight_path = str(
            t_phase_calibration_weight_path or DEFAULT_T_PHASE_CALIBRATION_WEIGHT
        )
        self.t_phase_calibration_chunk_size = int(t_phase_calibration_chunk_size)
        if wavelengths_nm is None:
            wavelengths_nm = torch.arange(450.0, 631.0, 20.0, dtype=torch.float32)
        wavelengths_nm = torch.as_tensor(wavelengths_nm, dtype=torch.float32)
        lambda_norm = (wavelengths_nm - wavelengths_nm.min()) / (wavelengths_nm.max() - wavelengths_nm.min())
        self.register_buffer('wavelengths_nm', wavelengths_nm)
        self.register_buffer('lambda_norms', lambda_norm)
        scale = torch.as_tensor(transmission_scale, dtype=torch.float32)
        if scale.ndim == 0:
            scale = scale.view(1)
        self.register_buffer('transmission_scale', scale)
        self.renderer = BatchedYuanZhuStructureRenderer()
        generator = torch.Generator(device='cpu')
        generator.manual_seed(int(init_seed))
        u = torch.rand((self.cell_side, self.cell_side, 10), generator=generator, dtype=torch.float32)
        u = torch.clamp(u, 1e-6, 1.0 - 1e-6)
        initial = torch.log(u) - torch.log1p(-u)
        self.structure_latents = nn.Parameter(initial)
        self.pmcf = pmcf_base.PMCFNet(H=64, W=64)
        state_dict = torch.load(self.pmcf_weight_path, map_location='cpu', weights_only=True)
        self.pmcf.load_state_dict(state_dict)
        self.pmcf.eval()
        for parameter in self.pmcf.parameters():
            parameter.requires_grad_(False)
        self.t_phase_calibrator = None
        if self.use_t_phase_calibration:
            self.t_phase_calibrator = load_t_phase_calibration_head(
                self.t_phase_calibration_weight_path,
                map_location='cpu',
            )
            for parameter in self.t_phase_calibrator.parameters():
                parameter.requires_grad_(False)
        self.to(device)

    @property
    def device(self):
        return self.structure_latents.device

    @property
    def num_wavelengths(self):
        return int(self.wavelengths_nm.numel())

    def train(self, mode=True):
        super().train(mode)
        self.pmcf.eval()
        if self.t_phase_calibrator is not None:
            self.t_phase_calibrator.eval()
        return self

    def project_field(self, e_pred):
        field = e_pred[:, 0].float() + 1j * e_pred[:, 1].float()
        if self.projection == 'mean':
            return field.mean(dim=(-2, -1))
        if self.projection == 'center':
            return field[:, field.shape[-2] // 2, field.shape[-1] // 2]
        raise ValueError(f'Unsupported projection mode: {self.projection}')

    def normalize_transmission(self, t_period):
        scale = self.transmission_scale.to(device=t_period.device, dtype=t_period.real.dtype)
        if scale.numel() == 1:
            return t_period / torch.clamp(scale[0], min=1e-8)
        if scale.numel() == self.num_wavelengths:
            return t_period / torch.clamp(scale[:, None, None], min=1e-8)
        raise ValueError(
            f'transmission_scale must be scalar or length {self.num_wavelengths}, got {scale.numel()}.'
        )

    def apply_t_phase_calibration(self, eps, t_period):
        if self.t_phase_calibrator is None:
            return t_period, None
        self.t_phase_calibrator.eval()
        t_cell_wave = t_period.view(self.num_wavelengths, self.num_cells).transpose(0, 1).contiguous()
        t_pred = torch.stack([t_cell_wave.real.float(), t_cell_wave.imag.float()], dim=-1)
        lambda_norm = self.lambda_norms.to(device=t_period.device, dtype=t_pred.dtype).view(1, self.num_wavelengths, 1)
        chunk_size = max(1, int(self.t_phase_calibration_chunk_size))
        unit_chunks = []
        for start in range(0, self.num_cells, chunk_size):
            end = min(start + chunk_size, self.num_cells)
            eps_chunk = eps[start:end]
            t_chunk = t_pred[start:end]
            lambda_chunk = lambda_norm.expand(end - start, -1, -1)
            unit_chunks.append(self.t_phase_calibrator(eps_chunk, t_chunk, lambda_chunk))
        unit = torch.cat(unit_chunks, dim=0)
        t_cal = complex_mul_2ch(t_pred, unit)
        t_cal_complex = torch.complex(t_cal[..., 0], t_cal[..., 1])
        t_cal_period = t_cal_complex.transpose(0, 1).contiguous().view(
            self.num_wavelengths, self.cell_side, self.cell_side
        )
        return t_cal_period.to(dtype=t_period.dtype), unit

    def forward(
        self,
        temperature=0.02,
        pmcf_chunk_size=None,
        pmcf_checkpoint=None,
        return_eps=True,
        hard_gate=False,
        gate_threshold=0.5,
    ):
        self.pmcf.eval()
        eps, aux = self.renderer(
            self.structure_latents,
            temperature=temperature,
            hard_gate=hard_gate,
            gate_threshold=gate_threshold,
        )
        eps = eps.to(self.device)
        num_pairs = self.num_cells * self.num_wavelengths
        chunk_size = max(1, int(pmcf_chunk_size or self.pmcf_chunk_size))
        use_checkpoint = self.pmcf_checkpoint if pmcf_checkpoint is None else bool(pmcf_checkpoint)
        t_chunks = []
        for start in range(0, num_pairs, chunk_size):
            end = min(start + chunk_size, num_pairs)
            pair_ids = torch.arange(start, end, device=self.device, dtype=torch.long)
            cell_ids = torch.div(pair_ids, self.num_wavelengths, rounding_mode='floor')
            wave_ids = pair_ids.remainder(self.num_wavelengths)
            eps_batch = eps[cell_ids]
            lambda_batch = self.lambda_norms[wave_ids].unsqueeze(1).to(self.device)
            def pmcf_project(eps_input, lambda_input):
                _, e_pred, *_ = self.pmcf(eps_input, lambda_input, correction_scale=1.0)
                return self.project_field(e_pred)

            if use_checkpoint and self.training and torch.is_grad_enabled():
                t_chunk = checkpoint(
                    pmcf_project,
                    eps_batch,
                    lambda_batch,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                t_chunk = pmcf_project(eps_batch, lambda_batch)
            t_chunks.append(t_chunk)
        t_pairs = torch.cat(t_chunks, dim=0)
        t_cell_wave = t_pairs.view(self.num_cells, self.num_wavelengths)
        t_period = t_cell_wave.transpose(0, 1).contiguous().view(
            self.num_wavelengths, self.cell_side, self.cell_side
        )
        t_period = self.normalize_transmission(t_period)
        t_period_raw = t_period
        phase_calibration_unit = None
        if self.use_t_phase_calibration:
            t_period, phase_calibration_unit = self.apply_t_phase_calibration(eps, t_period)
        result = {
            'T_period': t_period,
            'gate': aux['gate2'].view(self.cell_side, self.cell_side),
            'gate_effective': aux['gate2_effective'].view(self.cell_side, self.cell_side),
            'hard_gate': bool(hard_gate),
            't_phase_calibrated': bool(self.use_t_phase_calibration),
        }
        if return_eps:
            result['eps'] = eps
            result['aux'] = aux
            if self.use_t_phase_calibration:
                result['T_period_raw_pmcf'] = t_period_raw
                result['t_phase_calibration_unit'] = phase_calibration_unit
        return result

    @staticmethod
    def complex_abs_square(value):
        return value.real.square() + value.imag.square()

    @classmethod
    def complex_abs(cls, value):
        return torch.sqrt(cls.complex_abs_square(value) + 1e-12)

    @staticmethod
    def complex_transmission_smoothness(t_period):
        dx = t_period[:, :, 1:] - t_period[:, :, :-1]
        dy = t_period[:, 1:, :] - t_period[:, :-1, :]
        return (
            StructuralPMCFModulator.complex_abs_square(dx).mean()
            + StructuralPMCFModulator.complex_abs_square(dy).mean()
        )

    @staticmethod
    def efficiency_floor_loss(t_period, min_amplitude=0.0):
        if min_amplitude <= 0.0:
            return torch.zeros((), device=t_period.device, dtype=t_period.real.dtype)
        amplitude = StructuralPMCFModulator.complex_abs(t_period)
        return torch.relu(float(min_amplitude) - amplitude).square().mean()

    def gate_binary_loss(self, gate):
        return self.renderer.gate_binary_loss(gate)

    @staticmethod
    def modulation_stats(t_period):
        amplitude = StructuralPMCFModulator.complex_abs(t_period).detach()
        phase = torch.atan2(t_period.imag, t_period.real).detach()
        return {
            'amp_mean': float(amplitude.mean().cpu()),
            'amp_min': float(amplitude.min().cpu()),
            'amp_max': float(amplitude.max().cpu()),
            'phase_min': float(phase.min().cpu()),
            'phase_max': float(phase.max().cpu()),
        }
