import torch
import torch.nn as nn
from src.models.components.attn import MultiHeadAttention


class SelfAttentionLayer(nn.Module):

    def __init__(
        self, 
        d_model=256,
        nhead=8,
        dropout=0.0,
        rope=None,
    ):
        super().__init__()
        
        self.qc_in_proj = nn.Linear(d_model, d_model)
        self.kc_in_proj = nn.Linear(d_model, d_model)
        
        self.attn = MultiHeadAttention(
            embed_dim=d_model,
            v_dim=d_model, 
            num_heads=nhead, 
            dropout=dropout,
            q_proj=False,
            k_proj=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        self.rope = rope
        
        self._reset_parameters()
        
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qc_in_proj.weight)
        nn.init.constant_(self.qc_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.kc_in_proj.weight)
        nn.init.constant_(self.kc_in_proj.bias, 0.)
        
    def forward(
        self, 
        q_c,
        q_coords, 
        B, batch_offsets, batch,
        key_padding_mask=None,
        scene_ranges_min=None, scene_ranges_max=None,
        *args, **kwargs):
        
        #
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_gpu_dtype()
        else:
            dtype = q_c.dtype
        device = q_c.device
        
        #
        B = q_c.shape[0]
        tgt_len = src_len = q_c.shape[1]
        
        coords = q_coords - scene_ranges_min
        
        ###
        qc = self.qc_in_proj(q_c)
        kc = self.kc_in_proj(q_c)
                
        qc = qc.view(B, tgt_len, self.nhead, self.head_dim)
        if self.rope is not None:
            qc_r = self.rope(qc, coords)
        else:
            qc_r = qc
        q = qc_r.flatten(2)
        
        kc = kc.view(B, src_len, self.nhead, self.head_dim)
        if self.rope is not None:
            kc_r = self.rope(kc, coords)
        else:
            kc_r = kc
        k = kc_r.flatten(2)
        
        #
        v = q_c
        out, _ = self.attn(
            q, k, v,
            key_padding_mask=key_padding_mask,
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
        attn_mask_thres=0.1,
        with_query_pos=False,
        rope=None,
    ):
        super().__init__()
        
        self.qc_in_proj = nn.Linear(d_model, d_model)
        self.kc_in_proj = nn.Linear(d_model, d_model)
        
        self.with_query_pos = with_query_pos
        if with_query_pos:
            self.qp_in_proj = nn.Linear(d_model, d_model)
            self.kp_in_proj = nn.Linear(d_model, d_model)
        
        self.attn = MultiHeadAttention(
            embed_dim=d_model*2 if with_query_pos else d_model,
            v_dim=d_model,
            num_heads=nhead, 
            dropout=dropout,
            q_proj=False,
            k_proj=False,
        )
        
        self.nhead = nhead
        self.head_dim = d_model // nhead
        
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.attn_mask_thres = attn_mask_thres
        
        self.rope = rope

        self._reset_parameters()
        
    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.qc_in_proj.weight)
        nn.init.constant_(self.qc_in_proj.bias, 0.)
        nn.init.xavier_uniform_(self.kc_in_proj.weight)
        nn.init.constant_(self.kc_in_proj.bias, 0.)
        if self.with_query_pos:
            nn.init.xavier_uniform_(self.qp_in_proj.weight)
            nn.init.constant_(self.qp_in_proj.bias, 0.)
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
        scene_ranges_min=None, scene_ranges_max=None,
        *args, **kwargs):
        
        #
        device = q_c.device
        
        #
        src_len = k_c.shape[1]
        tgt_len = q_c.shape[1]
        
        
        ###
        if pred_masks is not None:
            attn_mask = torch.ones((B, tgt_len, src_len), dtype=torch.bool, device=device)
            for i in range(B):
                inv_pred_mask = (pred_masks[i].sigmoid() < self.attn_mask_thres).bool()
                inv_pred_mask[torch.where(inv_pred_mask.sum(-1) == inv_pred_mask.shape[-1])] = False
                attn_mask[i,:inv_pred_mask.shape[0],:inv_pred_mask.shape[1]] = inv_pred_mask
        else:
            attn_mask = None
        
        q_coords_ = q_coords - scene_ranges_min
        kv_coords_ = kv_coords - scene_ranges_min
        
        ###
        qc = self.qc_in_proj(q_c)
        kc = self.kc_in_proj(k_c)
        
        # Reshape to [B, tgt_len, nhead, head_dim]
        qc = qc.view(B, tgt_len, self.nhead, self.head_dim)
        if self.rope is not None:
            qc_r = self.rope(qc, q_coords_)
        else:
            qc_r = qc
        
        if self.with_query_pos:
            qp = self.qp_in_proj(q_p)
            qp = qp.view(B, tgt_len, self.nhead, self.head_dim)
            q = torch.cat((qc_r, qp), dim=-1).flatten(2)
        else:
            q = qc_r.flatten(2)

        # Reshape to [B, src_len, nhead, head_dim]
        kc = kc.view(B, src_len, self.nhead, self.head_dim)
        if self.rope is not None:
            kc_r = self.rope(kc, kv_coords_)
        else:
            kc_r = kc
        
        if self.with_query_pos:
            kp = self.kp_in_proj(k_p)
            kp = kp.view(B, src_len, self.nhead, self.head_dim)
            k = torch.cat((kc_r, kp), dim=-1).flatten(2)
        else:
            k = kc_r.flatten(2)
        
        #
        out, _ = self.attn(q, k, v, 
                           key_padding_mask=key_padding_mask, 
                           attn_mask=attn_mask,
        )
        #
                
        out = self.dropout(out) + q_c
        out = self.norm(out)
        
        return out