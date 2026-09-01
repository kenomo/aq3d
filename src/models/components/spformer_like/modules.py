import torch
import torch.nn as nn


class SelfAttentionLayer(nn.Module):

    def __init__(
        self, 
        d_model=256, 
        nhead=8,
        dropout=0.0
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
                
    def forward(self, x, *args, **kwargs):
        q = k = x
        output, _ = self.attn(q, k, x)
        output = self.dropout(output)
        output = output + x
        output = self.norm(output)
        return output


class CrossAttentionLayer(nn.Module):

    def __init__(
        self, 
        d_model=256, 
        nhead=8, 
        dropout=0.0
    ):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, source, query, batch_offsets, pred_masks, *args, **kwargs):
        B = len(batch_offsets) - 1
        outputs = []
        
        for i in range(B):
            start_id, end_id = batch_offsets[i], batch_offsets[i + 1]
            k = v = source[start_id:end_id].unsqueeze(0)
            
            attn_mask = (pred_masks[i].sigmoid() < 0.5).bool()
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False
            output, _ = self.attn(query[i].unsqueeze(0), k, v, attn_mask=attn_mask)
            
            output = self.dropout(output)
            output = output + query[i]
            output = self.norm(output)
            outputs.append(output)
            
        outputs = torch.cat(outputs, dim=0)
        return outputs