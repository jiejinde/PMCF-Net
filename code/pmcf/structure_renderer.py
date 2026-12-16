import torch
import torch.nn as nn


class BatchedYuanZhuStructureRenderer(nn.Module):
    """Vectorized renderer for one or two constrained pillars.

    Each meta-atom uses the same 10 latent variables as FixedCylinderGLOnet:
    latents[0:3] for the single-cylinder branch, latents[3:9] for the
    double-cylinder branch, and latents[9] for the single/double gate.
    """

    def __init__(
        self,
        nx=64,
        ny=64,
        l_phys_nm=350.0,
        d_min_phys_nm=50.0,
        eps_si=1.0,
        eps_air=0.0,
        single_size_floor=0.55,
        double_size_floor=0.30,
        gate_sharpness=4.0,
        split_sharpness=1.0,
        smooth_blend=0.02,
    ):
        super().__init__()
        self.nx = int(nx)
        self.ny = int(ny)
        self.l_phys_nm = float(l_phys_nm)
        self.d_min_phys_nm = float(d_min_phys_nm)
        self.l_norm = 1.0
        self.w_min = self.d_min_phys_nm / self.l_phys_nm
        self.eps_si = float(eps_si)
        self.eps_air = float(eps_air)
        self.single_size_floor = float(single_size_floor)
        self.double_size_floor = float(double_size_floor)
        self.gate_sharpness = float(gate_sharpness)
        self.split_sharpness = float(split_sharpness)
        self.smooth_blend = float(smooth_blend)
        x = torch.linspace(0.0, self.l_norm, self.nx, dtype=torch.float32)
        y = torch.linspace(0.0, self.l_norm, self.ny, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
        self.register_buffer('grid_x', grid_x)
        self.register_buffer('grid_y', grid_y)

    @staticmethod
    def draw_logit_uniform(shape, device=None, dtype=torch.float32, eps=1e-6):
        u = torch.rand(shape, device=device, dtype=dtype)
        u = torch.clamp(u, eps, 1.0 - eps)
        return torch.log(u) - torch.log1p(-u)

    def circle_level_set(self, cx, cy, radius):
        x = self.grid_x.unsqueeze(0)
        y = self.grid_y.unsqueeze(0)
        return radius[:, None, None] - torch.sqrt(
            (x - cx[:, None, None]).square()
            + (y - cy[:, None, None]).square()
            + 1e-12
        )

    @staticmethod
    def soft_step(phi, temperature):
        temperature_tensor = torch.as_tensor(temperature, dtype=phi.dtype, device=phi.device)
        temperature_tensor = torch.clamp(temperature_tensor, min=1e-4)
        return torch.sigmoid(phi / temperature_tensor)

    @staticmethod
    def smooth_max(a, b, blend):
        blend_tensor = torch.as_tensor(blend, dtype=a.dtype, device=a.device)
        blend_tensor = torch.clamp(blend_tensor, min=1e-4)
        stacked = torch.stack([a / blend_tensor, b / blend_tensor], dim=0)
        return blend_tensor * torch.logsumexp(stacked, dim=0)

    def to_phys_nm_centered(self, value):
        return (value - 0.5) * self.l_phys_nm

    def render_single_branch(self, z_single):
        z_size, z_shift_x, z_shift_y = z_single.unbind(dim=-1)
        size_use = self.single_size_floor + (1.0 - self.single_size_floor) * torch.sigmoid(z_size)
        diameter = self.w_min + (self.l_norm - 3.0 * self.w_min) * size_use
        shift_x = torch.sigmoid(z_shift_x)
        shift_y = torch.sigmoid(z_shift_y)
        edge_extra_x = self.l_norm - diameter - 2.0 * self.w_min
        edge_extra_y = self.l_norm - diameter - 2.0 * self.w_min
        edge_left_x = self.w_min + edge_extra_x * shift_x
        edge_left_y = self.w_min + edge_extra_y * shift_y
        edge_right_x = self.w_min + edge_extra_x * (1.0 - shift_x)
        edge_right_y = self.w_min + edge_extra_y * (1.0 - shift_y)
        cx = edge_left_x + 0.5 * diameter
        cy = edge_left_y + 0.5 * diameter
        phi = self.circle_level_set(cx, cy, 0.5 * diameter)
        zeros = torch.zeros_like(cx)
        params = torch.stack(
            [
                torch.stack([self.to_phys_nm_centered(cx), self.to_phys_nm_centered(cy), diameter * self.l_phys_nm], dim=-1),
                torch.stack([zeros, zeros, zeros], dim=-1),
            ],
            dim=1,
        )
        aux = {
            'size_use_single': size_use,
            'd_single_phys': diameter * self.l_phys_nm,
            'edge_left_single_x_phys': edge_left_x * self.l_phys_nm,
            'edge_right_single_x_phys': edge_right_x * self.l_phys_nm,
            'edge_left_single_y_phys': edge_left_y * self.l_phys_nm,
            'edge_right_single_y_phys': edge_right_y * self.l_phys_nm,
        }
        return phi, params, aux

    def render_double_branch(self, z_double):
        z_size, z_split, z_gap_x, z_shift_x, z_gap_y, z_shift_y = z_double.unbind(dim=-1)
        size_use = self.double_size_floor + (1.0 - self.double_size_floor) * torch.sigmoid(z_size)
        split = torch.sigmoid(self.split_sharpness * z_split)
        extra_budget = self.l_norm - 5.0 * self.w_min
        extra_diameter = extra_budget * size_use
        slack_budget = extra_budget * (1.0 - size_use)
        d1 = self.w_min + extra_diameter * split
        d2 = self.w_min + extra_diameter * (1.0 - split)
        gap_frac_x = torch.sigmoid(z_gap_x)
        gap_frac_y = torch.sigmoid(z_gap_y)
        shift_x = torch.sigmoid(z_shift_x)
        shift_y = torch.sigmoid(z_shift_y)
        gap_x = self.w_min + slack_budget * gap_frac_x
        gap_y = self.w_min + slack_budget * gap_frac_y
        edge_extra_x = slack_budget * (1.0 - gap_frac_x)
        edge_extra_y = slack_budget * (1.0 - gap_frac_y)
        edge_left_x = self.w_min + edge_extra_x * shift_x
        edge_left_y = self.w_min + edge_extra_y * shift_y
        edge_right_x = self.w_min + edge_extra_x * (1.0 - shift_x)
        edge_right_y = self.w_min + edge_extra_y * (1.0 - shift_y)
        c1x = edge_left_x + 0.5 * d1
        c2x = edge_left_x + d1 + gap_x + 0.5 * d2
        c1y = edge_left_y + 0.5 * d1
        c2y = edge_left_y + d1 + gap_y + 0.5 * d2
        phi1 = self.circle_level_set(c1x, c1y, 0.5 * d1)
        phi2 = self.circle_level_set(c2x, c2y, 0.5 * d2)
        phi = self.smooth_max(phi1, phi2, self.smooth_blend)
        params = torch.stack(
            [
                torch.stack([self.to_phys_nm_centered(c1x), self.to_phys_nm_centered(c1y), d1 * self.l_phys_nm], dim=-1),
                torch.stack([self.to_phys_nm_centered(c2x), self.to_phys_nm_centered(c2y), d2 * self.l_phys_nm], dim=-1),
            ],
            dim=1,
        )
        aux = {
            'size_use_double': size_use,
            'split_double': split,
            'd1_double_phys': d1 * self.l_phys_nm,
            'd2_double_phys': d2 * self.l_phys_nm,
            'gap_double_x_phys': gap_x * self.l_phys_nm,
            'gap_double_y_phys': gap_y * self.l_phys_nm,
            'edge_left_double_x_phys': edge_left_x * self.l_phys_nm,
            'edge_right_double_x_phys': edge_right_x * self.l_phys_nm,
            'edge_left_double_y_phys': edge_left_y * self.l_phys_nm,
            'edge_right_double_y_phys': edge_right_y * self.l_phys_nm,
        }
        return phi, params, aux

    def render_eps_from_phi(self, phi, temperature):
        eps = self.soft_step(phi, temperature)
        return self.eps_air + (self.eps_si - self.eps_air) * eps

    def forward(self, latents, temperature=0.02, hard_gate=False, gate_threshold=0.5):
        if latents.shape[-1] != 10:
            raise ValueError(f'Expected latents with last dimension 10, got {latents.shape}.')
        flat_latents = latents.reshape(-1, 10)
        z_single = flat_latents[:, :3]
        z_double = flat_latents[:, 3:9]
        z_gate = flat_latents[:, 9]
        gate2 = torch.sigmoid(self.gate_sharpness * z_gate)
        if hard_gate:
            gate2_hard = (gate2 >= float(gate_threshold)).to(dtype=gate2.dtype)
            gate2_effective = gate2 + (gate2_hard - gate2).detach()
        else:
            gate2_hard = gate2
            gate2_effective = gate2
        phi_single, params_single, aux_single = self.render_single_branch(z_single)
        phi_double, params_double, aux_double = self.render_double_branch(z_double)
        eps_single = self.render_eps_from_phi(phi_single, temperature)
        eps_double = self.render_eps_from_phi(phi_double, temperature)
        eps_mix = (1.0 - gate2_effective[:, None, None]) * eps_single + gate2_effective[:, None, None] * eps_double
        phi_mix = (1.0 - gate2_effective[:, None, None]) * phi_single + gate2_effective[:, None, None] * phi_double
        dist_double = (
            (params_double[:, 0, 0] - params_double[:, 1, 0]).square()
            + (params_double[:, 0, 1] - params_double[:, 1, 1]).square()
        )
        presence = torch.stack([torch.ones_like(gate2_effective), gate2_effective], dim=-1)
        aux = {
            'gate2': gate2,
            'gate2_effective': gate2_effective,
            'gate2_hard': gate2_hard,
            'presence': presence,
            'dist_double': dist_double,
            'phi_single': phi_single,
            'phi_double': phi_double,
            'phi_mix': phi_mix,
            'eps_single': eps_single,
            'eps_double': eps_double,
            'params_single': params_single,
            'params_double': params_double,
        }
        aux.update(aux_single)
        aux.update(aux_double)
        return eps_mix.unsqueeze(1), aux

    @staticmethod
    def gate_binary_loss(gate):
        return torch.mean(4.0 * gate * (1.0 - gate))
