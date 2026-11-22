import torch
import torch.nn.functional as F
import torch.nn as nn


def fourier_encoding(x, gauss):
    # gauss = torch.randn(3, d_model // 2) * gauss_scale
    x_proj = (2. * torch.pi * x) @ gauss
    return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


# From https://github.com/YilmazKadir/Volt
class RoPE(nn.Module):
    def __init__(
        self,
        theta: float = 100.0,
        head_split: tuple = (12, 12, 8),
        grid_size: float = 0.1,
        max_grid_size: tuple = (1024, 1024, 512),
    ) -> None:
        super().__init__()
        
        freqs_x = 1.0 / theta ** torch.linspace(0, 1, head_split[0] // 2)
        freqs_y = 1.0 / theta ** torch.linspace(0, 1, head_split[1] // 2)
        freqs_z = 1.0 / theta ** torch.linspace(0, 1, head_split[2] // 2)

        self.grid_size = grid_size
        self.head_split = head_split
        self.max_grid_size = max_grid_size
        
        # Precompute the complex values for the maximum possible grid size
        self.register_buffer(
            "cis_cache_x", self._precompute(freqs_x, max_grid_size[0]), persistent=False
        ) # shape [max_grid_size[0], head_split[0]]
        self.register_buffer(
            "cis_cache_y", self._precompute(freqs_y, max_grid_size[1]), persistent=False
        ) # shape [max_grid_size[1], head_split[1]]
        self.register_buffer(
            "cis_cache_z", self._precompute(freqs_z, max_grid_size[2]), persistent=False
        ) # shape [max_grid_size[2], head_split[2]]

    def _precompute(self, freqs, max_pos):
        # Create a lookup table [max_pos, dim]
        freqs_pos = torch.outer(torch.arange(max_pos).float(), freqs)
        return torch.polar(torch.ones_like(freqs_pos), freqs_pos)

    def forward(self, x, coords):
        # x [B, num_tokens, num_heads, head_dim]
        # coords [B, num_tokens, 3]
        
        indices = torch.div(coords, self.grid_size, rounding_mode='floor').long()
        indices = indices.clamp(min=0)
        
        assert indices[..., 0].max() < self.max_grid_size[0], f"X coordinate exceeds max grid size {self.max_grid_size[0]}"
        assert indices[..., 1].max() < self.max_grid_size[1], f"Y coordinate exceeds max grid size {self.max_grid_size[1]}"
        assert indices[..., 2].max() < self.max_grid_size[2], f"Z coordinate exceeds max grid size {self.max_grid_size[2]}"
        
        cis_x = self.cis_cache_x[indices[..., 0]]
        cis_y = self.cis_cache_y[indices[..., 1]]
        cis_z = self.cis_cache_z[indices[..., 2]]
        freqs_cis = torch.cat([cis_x, cis_y, cis_z], dim=-1).unsqueeze(2) # [B, num_tokens, 1, head_dim // 2]
        
        x_ = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        x_out = torch.view_as_real(x_ * freqs_cis).flatten(-2).to(x.dtype)
        return x_out


class CosineClassifier(nn.Module):
    def __init__(self, 
                 in_features, 
                 out_features, 
                 scale=20.0,
                 scale_trainable=False):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if scale_trainable:
            self.scale = nn.Parameter(torch.tensor(float(scale)))
        else:
            self.scale = scale

        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        # x: [..., d_model]
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return F.linear(x_norm, w_norm) * self.scale
    

class AbsolutePositionalEncoder(nn.Module):
    def __init__(
        self,
        out_channel=256,
        gauss_scale=1.0,
    ):
        super().__init__()
        
        self.register_buffer("B_gauss", torch.randn(3, out_channel // 2) * gauss_scale)
    
    @torch.no_grad()
    def forward(self, xyz, batch_offsets=None, normalize=False):
        xyz_copy = xyz.clone()
        
        if normalize:
            assert batch_offsets is not None, "batch_offsets must be provided when normalize is True."
                    
        if normalize and batch_offsets is not None:
            for i in range(len(batch_offsets) - 1):
                start_id, end_id = batch_offsets[i], batch_offsets[i + 1]
                xyz_segment = xyz_copy[start_id:end_id]
                xyz_copy[start_id:end_id] = (xyz_segment - xyz_segment.min(0).values) / (xyz_segment.max(0).values - xyz_segment.min(0).values)
                    
        encoding = fourier_encoding(xyz_copy, self.B_gauss)
        return encoding


class FFN(nn.Module):
    def __init__(
        self, 
        d_model=256, 
        output_dim=None,
        hidden_dim=1024, 
        dropout=0.0, 
        activation_fn=nn.GELU,
        use_residual=True,
        use_norm=True,
        num_layers=2,
    ):
        super().__init__()
        assert num_layers >= 2, "FFN must have at least 2 layers."
        self.num_layers = num_layers
        output_dim = output_dim or d_model
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([d_model] + h, h + [output_dim]))
        
        self.use_residual = use_residual
        if self.use_residual:
            if d_model != output_dim:
                self.fast_path = nn.Linear(d_model, output_dim)
            else:
                self.fast_path = nn.Identity()
        self.use_norm = use_norm
        
        self.activation_fn = activation_fn()
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        
    def forward(self, x):
        input_x = x
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < self.num_layers - 1:
                x = self.activation_fn(x)
                x = self.dropout(x)
        
        x = self.dropout(x)
        
        if self.use_residual:
            x = x + self.fast_path(input_x)
            
        if self.use_norm:
            x = self.norm(x)
            
        return x