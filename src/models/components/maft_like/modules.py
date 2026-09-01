import torch
import torch.nn.functional as F
import torch.nn as nn
from src.models.components.attn import MultiHeadAttention


class MLP(nn.Module):
    def __init__(
        self, 
        input_dim, 
        hidden_dim, 
        output_dim, 
        num_layers
    ):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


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
        
        self.attn = MultiHeadAttention(
            embed_dim=d_model, 
            num_heads=nhead, 
            dropout=dropout,
            q_proj=False,
            k_proj=False,
            rel_pos_q=False,
            rel_pos_k=False,
            rel_pos_v=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()
        
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qc_in_proj.weight)
        nn.init.constant_(self.qc_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.qp_in_proj.weight)
        nn.init.constant_(self.qp_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.kc_in_proj.weight)
        nn.init.constant_(self.kc_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.kp_in_proj.weight)        
        nn.init.constant_(self.kp_in_proj.bias, 0.)
        
    def forward(
        self, 
        q_c, q_p,
        *args, **kwargs):
        
        ###
        qc = self.qc_in_proj(q_c)
        qp = self.qp_in_proj(q_p)
        kc = self.kc_in_proj(q_c)
        kp = self.kp_in_proj(q_p)
        
        q = qc + qp
        k = kc + kp
        
        #
        v = q_c
        out, _ = self.attn(q, k, v)
        # 
        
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
            rel_pos_q=True,
            rel_pos_k=True,
            rel_pos_v=True,
            rel_pos_content_dim=d_model,
            rel_pos_dim=3,
            rel_n=grid_n*2,
        )
        
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.attn_mask_thres = attn_mask_thres
        self.grid_n = grid_n
        self.grid_size = grid_size
        
        self._reset_parameters()
        
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qc_in_proj.weight)
        nn.init.constant_(self.qc_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.qp_in_proj.weight)
        nn.init.constant_(self.qp_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.kc_in_proj.weight)
        nn.init.constant_(self.kc_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.kp_in_proj.weight)        
        nn.init.constant_(self.kp_in_proj.bias, 0.)
    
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
        # rel_idx = torch.zeros((B, tgt_len, src_len, 3), dtype=torch.long, device=device)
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
        
        #
        out, _ = self.attn(q, k, v, 
                           key_padding_mask=key_padding_mask, 
                           attn_mask=attn_mask,
                           rel_idx=rel_idx)
        #
                
        out = self.dropout(out) + q_c
        out = self.norm(out)
        
        return out