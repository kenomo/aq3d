import torch
import torch.nn as nn
from src.models.components.attn import MultiHeadAttention
from src.models.components.modules import fourier_encoding
from torchvision.ops import Conv2dNormActivation


class SelfAttentionLayer(nn.Module):

    def __init__(
        self, 
        d_model=256, 
        nhead=8,
        dropout=0.0,
    ):
        super().__init__()
        
        self.qc_in_proj = nn.Linear(d_model, d_model)
        self.qp_in_proj = nn.Linear(d_model, d_model)
        self.kc_in_proj = nn.Linear(d_model, d_model)
        self.kp_in_proj = nn.Linear(d_model, d_model)
        
        self.nhead = nhead
        self.attn = MultiHeadAttention(
            embed_dim=d_model, 
            num_heads=nhead, 
            dropout=dropout,
            q_proj=False,
            k_proj=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        pos_dim = 16 * 4
        self.register_buffer("B_gauss", torch.randn(6, pos_dim // 2) * 1.0)
        
        self.pos_proj = Conv2dNormActivation(
            pos_dim,
            nhead,
            kernel_size=1,
            inplace=True,
            norm_layer=None,
            activation_layer=nn.ReLU,
        )
        
    def box_rel_encoding(self, src_boxes, tgt_boxes, eps=1e-5):
        # construct position relation
        xy1, wh1 = src_boxes.split([3, 3], -1)
        xy2, wh2 = tgt_boxes.split([3, 3], -1)
        delta_xy = torch.abs(xy1.unsqueeze(-2) - xy2.unsqueeze(-3))
        delta_xy = torch.log(delta_xy / (wh1.unsqueeze(-2) + eps) + 1.0)
        delta_wh = torch.log((wh1.unsqueeze(-2) + eps) / (wh2.unsqueeze(-3) + eps))
        pos_embed = torch.cat([delta_xy, delta_wh], -1)
        return pos_embed
        
    def forward(
        self, 
        q_c, q_p,
        q_coords, spp_coords,
        pred_masks, 
        B, batch_offsets, batch, 
        key_padding_mask=None,
        *args, **kwargs):
        
        #
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_gpu_dtype()
        else:
            dtype = q_c.dtype
        device = q_c.device
        
        #
        tgt_len = src_len = q_c.shape[1]
        
        
        ###
        qc = self.qc_in_proj(q_c)
        qp = self.qp_in_proj(q_p)
        kc = self.kc_in_proj(q_c)
        kp = self.kp_in_proj(q_p)
        
        q = qc + qp
        k = kc + kp
        
        #
        attn_mask = None
        if pred_masks is not None:
            rel_encodings = []
            for b in range(B):
                pred_mask = pred_masks[b].sigmoid() > 0.5
                pred_mask[torch.arange(pred_mask.shape[0]), pred_masks[b].max(1)[1]] = True
                coords = spp_coords[b, :pred_mask.shape[1]].unsqueeze(0).expand(pred_mask.shape[0], -1, -1).clone() # (tgt_len, src_len, 3)
                min_coords = coords.masked_fill(~pred_mask.unsqueeze(-1), float('inf')).min(dim=1).values
                max_coords = coords.masked_fill(~pred_mask.unsqueeze(-1), float('-inf')).max(dim=1).values
                center_coords = (min_coords + max_coords) / 2
                bbox = max_coords - min_coords
                
                cated = torch.cat([center_coords, bbox], dim=-1) # (tgt_len, 6)
                with torch.no_grad():
                    rel_encoding = self.box_rel_encoding(cated, cated) # (tgt_len, tgt_len, 6)
                    rel_encoding = fourier_encoding(rel_encoding, self.B_gauss)
                rel_encodings.append(rel_encoding.permute(2, 0, 1)) # (pos_dim, tgt_len, tgt_len)
            rel_encodings = torch.stack(rel_encodings, dim=0)
            attn_mask = self.pos_proj(rel_encodings)
            
        #
        v = q_c
        out, _ = self.attn(
            q, k, v,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
        )
        
        out = self.dropout(out) + q_c
        out = self.norm(out)
            
        return out
    

class CrossAttentionLayer(nn.Module):

    def __init__(
        self, 
        d_model=256, 
        nhead=8, 
        dropout=0.0,
        grid_size=0.1,
        grid_n=24,
        attn_mask_thres=0.1,
        rel_pos_dim=3,
    ):
        super().__init__()
        
        self.qc_in_proj = nn.Linear(d_model, d_model)
        self.qp_in_proj = nn.Linear(d_model, d_model)
        self.kc_in_proj = nn.Linear(d_model, d_model)
        self.kp_in_proj = nn.Linear(d_model, d_model)
        
        self.attn = MultiHeadAttention(
            embed_dim=d_model*2,
            v_dim=d_model,
            num_heads=nhead, 
            dropout=dropout,
            q_proj=False,
            k_proj=False,
            rel_pos_content_dim=d_model,
            rel_pos_dim=rel_pos_dim,
            rel_n=grid_n*2,
            rel_pos_q=True,
            rel_pos_k=True,
            rel_pos_v=True,
        )
        
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.attn_mask_thres = attn_mask_thres
        
        self.rel_pos_dim = rel_pos_dim
        self.grid_n = grid_n
        self.grid_size = grid_size

    def forward(
        self, 
        q_c, q_p,
        k_c, k_p,
        v, 
        key_padding_mask,
        q_coords, kv_coords,
        pred_masks,
        B, batch_offsets, batch,
        use_attn_mask=True,
        is_first_layer=False,
        extra_ultra_add=None,
        *args, **kwargs):
        
        #
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_gpu_dtype()
        else:
            dtype = q_c.dtype
        device = q_c.device
        
        #
        src_len = k_c.shape[1]
        tgt_len = q_c.shape[1]
        
        
        ###
        # attn mask computation
        if use_attn_mask and pred_masks is not None:
            attn_mask = torch.ones((B, tgt_len, src_len), dtype=torch.bool, device=device)
            for i in range(B):
                inv_pred_mask = (pred_masks[i].sigmoid() < self.attn_mask_thres).bool()
                inv_pred_mask[torch.where(inv_pred_mask.sum(-1) == inv_pred_mask.shape[-1])] = False
                attn_mask[i][:,:inv_pred_mask.shape[1]] = inv_pred_mask
        else:
            attn_mask = None

        ###
        # rel pos idx computation
        # q_coords [B, tgt_len, 3], kv_coords [B, src_len, 3]
        dists = q_coords.unsqueeze(2) - kv_coords.unsqueeze(1) # (B, tgt_len, src_len, 3)
        quant_dists = torch.div(dists, self.grid_size, rounding_mode='floor').long()
        quant_dists = quant_dists.clamp(min=-self.grid_n, max=self.grid_n - 1) + self.grid_n
        rel_idx = quant_dists
            
        ###
        qc = self.qc_in_proj(q_c)
        qp = self.qp_in_proj(q_p)
        kc = self.kc_in_proj(k_c)
        kp = self.kp_in_proj(k_p)
        
        if is_first_layer:
            assert extra_ultra_add is not None, "Provide extra_ultra_add"
            qc = qc + extra_ultra_add
            kc = kc + kp
                
        # Reshape to [B, tgt_len, nhead, head_dim]
        qc = qc.view(B, tgt_len, self.nhead, self.head_dim)
        qp = qp.view(B, tgt_len, self.nhead, self.head_dim)
        q = torch.cat((qc, qp), dim=-1).flatten(2)

        # Reshape to [B, src_len, nhead, head_dim]
        kc = kc.view(B, src_len, self.nhead, self.head_dim)
        kp = kp.view(B, src_len, self.nhead, self.head_dim)
        k = torch.cat((kc, kp), dim=-1).flatten(2)    
        
        out, _ = self.attn(q, k, v, 
                           key_padding_mask=key_padding_mask, 
                           attn_mask=attn_mask,
                           rel_idx=rel_idx,)
        
        out = self.dropout(out) + q_c
        out = self.norm(out)
        
        return out