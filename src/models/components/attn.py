import torch
import torch.nn.functional as F
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    def __init__(
        self, 
        embed_dim=256, 
        v_dim=None,
        num_heads=8, 
        dropout=0.0,
        q_proj=True,
        k_proj=True,
        v_proj=True,
        rel_pos_bias=False,
        rel_pos_q=False,
        rel_pos_k=False,
        rel_pos_v=False,
        rel_pos_content_dim=None,
        rel_pos_dim=1,
        rel_n=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        
        self.v_dim = v_dim if v_dim is not None else embed_dim
        self.head_dim = embed_dim // num_heads
        self.v_head_dim = self.v_dim // num_heads
        if rel_pos_content_dim is not None:
            self.rel_pos_content_head_dim = rel_pos_content_dim // num_heads
            assert self.rel_pos_content_head_dim * num_heads == rel_pos_content_dim, "rel_pos_content_dim must be divisible by num_heads"
        else:
            self.rel_pos_content_head_dim = None

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        assert self.v_head_dim * num_heads == self.v_dim, "v_dim must be divisible by num_heads"
        
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        
        if q_proj:
            self.q_proj_weight = nn.Parameter(torch.empty((embed_dim, embed_dim), **factory_kwargs))
            self.q_proj_bias = nn.Parameter(torch.empty(embed_dim, **factory_kwargs))
        if k_proj:
            self.k_proj_weight = nn.Parameter(torch.empty((embed_dim, embed_dim), **factory_kwargs))
            self.k_proj_bias = nn.Parameter(torch.empty(embed_dim, **factory_kwargs))
        if v_proj:
            self.v_proj_weight = nn.Parameter(torch.empty((self.v_dim, self.v_dim), **factory_kwargs))
            self.v_proj_bias = nn.Parameter(torch.empty(self.v_dim, **factory_kwargs))
        
        self.out_proj = nn.Linear(self.v_dim, self.v_dim, bias=True, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)

        self.rel_pos_bias_table = None
        self.rel_pos_q_table = None
        self.rel_pos_k_table = None 
        self.rel_pos_v_table = None
        self.rel_pos_dim = rel_pos_dim
        self.rel_pos_content_dim = rel_pos_content_dim
        self.rel_n = rel_n
        if rel_pos_bias or rel_pos_q or rel_pos_k or rel_pos_v:
            assert rel_n is not None, "rel_n must be specified when relative position encodings are enabled"
        
        if rel_pos_bias and rel_n is not None:
            self.rel_pos_bias_table = nn.Parameter(torch.zeros((rel_n * rel_pos_dim, num_heads), **factory_kwargs))
        if rel_pos_q and rel_n is not None:
            if rel_pos_content_dim:
                self.rel_pos_q_table = nn.Parameter(torch.zeros((rel_n * rel_pos_dim, num_heads, self.rel_pos_content_head_dim), **factory_kwargs))
            else:
                self.rel_pos_q_table = nn.Parameter(torch.zeros((rel_n * rel_pos_dim, num_heads, self.head_dim), **factory_kwargs))
        if rel_pos_k and rel_n is not None:
            if rel_pos_content_dim:
                self.rel_pos_k_table = nn.Parameter(torch.zeros((rel_n * rel_pos_dim, num_heads, self.rel_pos_content_head_dim), **factory_kwargs))
            else:
                self.rel_pos_k_table = nn.Parameter(torch.zeros((rel_n * rel_pos_dim, num_heads, self.head_dim), **factory_kwargs))
        if rel_pos_v and rel_n is not None:
            self.rel_pos_v_table = nn.Parameter(torch.zeros((rel_n * rel_pos_dim, num_heads, self.v_head_dim), **factory_kwargs))
        
        self._reset_parameters()

    def _reset_parameters(self):
        if self.q_proj:
            nn.init.xavier_uniform_(self.q_proj_weight)
            nn.init.constant_(self.q_proj_bias, 0.0)
        if self.k_proj:
            nn.init.xavier_uniform_(self.k_proj_weight)
            nn.init.constant_(self.k_proj_bias, 0.0)
        if self.v_proj:
            nn.init.xavier_uniform_(self.v_proj_weight)
            nn.init.constant_(self.v_proj_bias, 0.0)
        
        if self.rel_pos_bias_table is not None:
            nn.init.xavier_uniform_(self.rel_pos_bias_table, gain=1.0)
        if self.rel_pos_q_table is not None:
            nn.init.xavier_uniform_(self.rel_pos_q_table, gain=1.0)
        if self.rel_pos_k_table is not None:
            nn.init.xavier_uniform_(self.rel_pos_k_table, gain=1.0)
        if self.rel_pos_v_table is not None:
            nn.init.xavier_uniform_(self.rel_pos_v_table, gain=1.0)
            
            
    def forward(
        self, 
        query, 
        key, 
        value,
        key_padding_mask=None,
        attn_mask=None,
        rel_idx=None,
        rel_q_content=None,
        rel_k_content=None,
        use_native_mha=False,
    ):
        B, q_len, _ = query.shape
        _, k_len, _ = key.shape
        v_len = k_len
        
        # reshape from (B, len, embed_dim) to (len, B, head_dim)
        q = query.transpose(0, 1) # (q_len, B, embed_dim)
        k = key.transpose(0, 1) # (k_len, B, embed_dim)
        v = value.transpose(0, 1) # (v_len, B, embed_dim)
        
        if rel_q_content is not None:
            rel_q_content = rel_q_content.transpose(0, 1) # (q_len, B, content_dim)
            assert self.rel_pos_content_head_dim is not None, "rel_pos_content_dim must be specified when rel_q_content is provided"
        if rel_k_content is not None:
            rel_k_content = rel_k_content.transpose(0, 1) # (k_len, B, content_dim)
            assert self.rel_pos_content_head_dim is not None, "rel_pos_content_dim must be specified when rel_k_content is provided"
        
        if key_padding_mask is None:
            key_padding_mask = torch.zeros((B, k_len), dtype=torch.bool, device=q.device)
        assert key_padding_mask.dtype == torch.bool, "key_padding_mask must be a bool tensor (True = ignore)"

        # input validation (shared by all paths)
        if attn_mask is not None:
            assert attn_mask.dtype == torch.bool or attn_mask.is_floating_point(), "attn_mask must be a bool (True = ignore) or a float (additive) tensor"
            assert attn_mask.shape in ((B, q_len, k_len), (B, self.num_heads, q_len, k_len)), "attn_mask shape must be (B, q_len, k_len) or (B, nhead, q_len, k_len)"
        has_rel_tables = any(
            table is not None
            for table in (self.rel_pos_bias_table, self.rel_pos_q_table, self.rel_pos_k_table, self.rel_pos_v_table)
        )
        if has_rel_tables:
            assert not use_native_mha, "Native MHA does not support relative position encodings"
            assert rel_idx is not None, "rel_idx is required, since relative position encodings are enabled"
            assert rel_idx.shape == (B, q_len, k_len, self.rel_pos_dim), "rel_idx shape must be (B, q_len, k_len, rel_pos_dim)"
            assert rel_idx.min() >= 0 and rel_idx.max() < self.rel_n, "rel_idx values must be in [0, rel_n)"
        else:
            assert rel_idx is None, "rel_idx given, but no relative position encoding is enabled"
        assert rel_q_content is None or self.rel_pos_q_table is not None, "rel_q_content given, but rel_pos_q is not enabled"
        assert rel_k_content is None or self.rel_pos_k_table is not None, "rel_k_content given, but rel_pos_k is not enabled"

        ###  Using torch built-in multi-head attention
        if use_native_mha:
            if attn_mask is not None:
                if attn_mask.dim() == 3: # attn_mask = [B, q_len, k_len]
                    attn_mask = attn_mask.repeat_interleave(self.num_heads, dim=0) # (B*nhead, q_len, k_len)
                elif attn_mask.dim() == 4: # attn_mask = [B, nhead, q_len, k_len]
                    attn_mask = attn_mask.reshape(B * self.num_heads, q_len, k_len) # (B*nhead, q_len, k_len)
                else:
                    raise ValueError("attn_mask must have 3 or 4 dimensions")
                if attn_mask.is_floating_point():
                    # match mask types (torch deprecates mixing bool and float masks)
                    key_padding_mask = torch.zeros_like(key_padding_mask, dtype=attn_mask.dtype).masked_fill(key_padding_mask, float('-inf'))

            assert self.q_proj and self.k_proj and self.v_proj, "Native MHA requires in-proj for q, k, v"
            assert self.embed_dim == self.v_dim, "Native MHA requires embed_dim == v_dim"
            assert rel_idx is None, "Native MHA does not support relative position indices"
            
            attn_output, _ = F.multi_head_attention_forward(
                query=q,
                key=k,
                value=v,
                embed_dim_to_check=self.embed_dim,
                num_heads=self.num_heads,
                in_proj_weight=None,
                in_proj_bias=torch.cat([self.q_proj_bias, self.k_proj_bias, self.v_proj_bias]),
                bias_k=None,
                bias_v=None,
                add_zero_attn=False,
                dropout_p=self.dropout.p,
                out_proj_weight=self.out_proj.weight,
                out_proj_bias=self.out_proj.bias,
                training=self.training,
                key_padding_mask=key_padding_mask,
                need_weights=False,
                attn_mask=attn_mask,
                use_separate_proj_weight=True,
                q_proj_weight=self.q_proj_weight,
                k_proj_weight=self.k_proj_weight,
                v_proj_weight=self.v_proj_weight,
                static_k=None,
                static_v=None,
                average_attn_weights=False,
                is_causal=False,
            )
            return attn_output.transpose(0, 1), None
        
        ###  Manual multi-head attention implementation
        # in projection
        if self.q_proj:
            q = F.linear(q, self.q_proj_weight, self.q_proj_bias)
        if self.k_proj:
            k = F.linear(k, self.k_proj_weight, self.k_proj_bias)
        if self.v_proj:
            v = F.linear(v, self.v_proj_weight, self.v_proj_bias)
        
        # attn mask and key padding mask combination
        assert key_padding_mask.shape == (B, k_len), "key_padding_mask shape must be (B, k_len)"
        key_padding_mask = key_padding_mask.unsqueeze(1).repeat_interleave(q_len, dim=1) # (B, q_len, k_len)
        if attn_mask is None:
            attn_mask = key_padding_mask
        else:
            if attn_mask.dim() == 4:
                # attn_mask = [B, nhead, q_len, k_len]
                key_padding_mask = key_padding_mask.unsqueeze(1).repeat_interleave(self.num_heads, dim=1) # [B, nhead, q_len, k_len]
            if attn_mask.dtype == torch.bool:
                assert attn_mask.shape == key_padding_mask.shape, "bool attn_mask shape must be (B, q_len, k_len) or (B, nhead, q_len, k_len)"
                attn_mask = attn_mask.logical_or(key_padding_mask)
            else:
                attn_mask = attn_mask.masked_fill(key_padding_mask, float('-inf'))
            # attn_mask.dim() == 3 or 4
                
        if attn_mask.dim() == 3: # attn_mask = [B, q_len, k_len]
            attn_mask = attn_mask.repeat_interleave(self.num_heads, dim=0)  # (B*nhead, q_len, k_len)
        elif attn_mask.dim() == 4: # attn_mask = [B, nhead, q_len, k_len]
            attn_mask = attn_mask.reshape(B * self.num_heads, q_len, k_len) # (B*nhead, q_len, k_len)
        else:
            raise ValueError("attn_mask must have 3 or 4 dimensions")
            
        if attn_mask.dtype == torch.bool:
            attn_mask_float = torch.zeros_like(attn_mask, dtype=q.dtype, device=q.device)
            attn_mask_float = attn_mask_float.masked_fill(attn_mask, float('-inf'))
        else:
            attn_mask_float = attn_mask.to(dtype=q.dtype)
    
        # standard pytorch implementation
        if rel_idx is None:
            q_sdpa = q.transpose(0, 1).view(B, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k_sdpa = k.transpose(0, 1).view(B, k_len, self.num_heads, self.head_dim).transpose(1, 2)
            v_sdpa = v.transpose(0, 1).view(B, v_len, self.num_heads, self.v_head_dim).transpose(1, 2)
            attn_mask_float_sdpa = attn_mask_float.view(B, self.num_heads, q_len, k_len)
            
            attn_output = F.scaled_dot_product_attention(
                query=q_sdpa,
                key=k_sdpa,
                value=v_sdpa,
                attn_mask=attn_mask_float_sdpa,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=False
            )
            attn_output = attn_output.transpose(1, 2).reshape(B, q_len, self.v_dim)
            attn_output = self.out_proj(attn_output)
            return attn_output, None
        
        ###
        scaling = math.sqrt(1.0 / float(self.head_dim))
        q = q * scaling
        
        # reshape from (len, B, embed_dim) to (B*nhead, len, head_dim)
        q = q.reshape(q_len, B * self.num_heads, self.head_dim).transpose(0, 1) # (B*nhead, q_len, head_dim)
        k = k.reshape(k_len, B * self.num_heads, self.head_dim).transpose(0, 1) # (B*nhead, k_len, head_dim)
        v = v.reshape(v_len, B * self.num_heads, self.v_head_dim).transpose(0, 1) # (B*nhead, v_len, v_head_dim)
        
        if rel_q_content is not None:
            rel_q_content = rel_q_content * scaling
            rel_q_content = rel_q_content.reshape(q_len, B * self.num_heads, self.rel_pos_content_head_dim).transpose(0, 1) # (B*nhead, q_len, content_dim)
        if rel_k_content is not None:
            rel_k_content = rel_k_content.reshape(k_len, B * self.num_heads, self.rel_pos_content_head_dim).transpose(0, 1) # (B*nhead, k_len, content_dim)
                        
        # learned bias
        attn_pos_bias = None
        if self.rel_pos_bias_table is not None and rel_idx is not None:
            if attn_pos_bias is None:
                attn_pos_bias = torch.zeros_like(attn_mask_float) # (B*nhead, q_len, k_len)
            
            # rel_idx # (B, q_len, k_len, rel_pos_dim)
            offsets = (torch.arange(self.rel_pos_dim, device=rel_idx.device) * self.rel_n).view(1, 1, 1, -1)
            bias_val = F.embedding(rel_idx + offsets, self.rel_pos_bias_table)
            attn_pos_bias += bias_val.sum(dim=3).permute(0, 3, 1, 2).reshape(B * self.num_heads, q_len, k_len)
        
        # query relative position bias
        if self.rel_pos_q_table is not None and rel_idx is not None:
            if attn_pos_bias is None:
                attn_pos_bias = torch.zeros_like(attn_mask_float) # (B*nhead, q_len, k_len)
                
            # rel_idx # (B, q_len, k_len, rel_pos_dim)
            # q # [B*nhead, q_len, head_dim]
            # q.reshape(B, self.num_heads, q_len, self.head_dim) # (B, nhead, q_len, head_dim)
            # rel_pos_q_table # (L * rel_pos_dim, nhead, head_dim)
            
            if rel_q_content is not None:
                q_dot_prod_table = torch.einsum('bnqh,lnh->nbql', rel_q_content.reshape(B, self.num_heads, q_len, self.rel_pos_content_head_dim), self.rel_pos_q_table) # (nhead, B, q_len, L * rel_pos_dim)
            elif self.rel_pos_content_dim is not None:
                q_dot_prod_table = torch.einsum('bnqh,lnh->nbql', q.reshape(B, self.num_heads, q_len, self.head_dim)[:, :, :, :self.rel_pos_content_head_dim], self.rel_pos_q_table) # (nhead, B, q_len, L * rel_pos_dim)
            else:
                q_dot_prod_table = torch.einsum('bnqh,lnh->nbql', q.reshape(B, self.num_heads, q_len, self.head_dim), self.rel_pos_q_table) # (nhead, B, q_len, L * rel_pos_dim)
            q_dot_prod_table = q_dot_prod_table.reshape(self.num_heads, B, q_len, self.rel_pos_dim, self.rel_n) # (nhead, B, q_len, rel_pos_dim, L)
            
            # q_dot_prod_table # (nhead, B, q_len, rel_pos_dim, L)
            r_idx = rel_idx.unsqueeze(0).permute(0, 1, 2, 4, 3).contiguous().expand(self.num_heads, -1, -1, -1, -1) # (nhead, B, q_len, rel_pos_dim, k_len)
            attn_pos_bias_query = torch.gather(q_dot_prod_table, dim=4, index=r_idx) # (nhead, B, q_len, rel_pos_dim, k_len)
            attn_pos_bias_query = attn_pos_bias_query.sum(dim=3) # (nhead, B, q_len, k_len)
            attn_pos_bias += attn_pos_bias_query.transpose(0, 1).reshape(B * self.num_heads, q_len, k_len) # (B*nhead, q_len, k_len)
        
        # key relative position bias
        if self.rel_pos_k_table is not None and rel_idx is not None:
            if attn_pos_bias is None:
                attn_pos_bias = torch.zeros_like(attn_mask_float) # (B*nhead, q_len, k_len)
                
            # rel_idx # (B, q_len, k_len, rel_pos_dim)
            # k # [B*nhead, k_len, head_dim]
            # k.reshape(B, self.num_heads, k_len, self.head_dim) # (B, nhead, k_len, head_dim)
            # rel_pos_k_table # (L * rel_pos_dim, nhead, head_dim)
            
            if rel_k_content is not None:
                k_dot_prod_table = torch.einsum('bnkh,lnh->nbkl', rel_k_content.reshape(B, self.num_heads, k_len, self.rel_pos_content_head_dim), self.rel_pos_k_table) # (nhead, B, k_len, L * rel_pos_dim)
            elif self.rel_pos_content_dim is not None:
                k_dot_prod_table = torch.einsum('bnkh,lnh->nbkl', k.reshape(B, self.num_heads, k_len, self.head_dim)[:, :, :, :self.rel_pos_content_head_dim], self.rel_pos_k_table) # (nhead, B, k_len, L * rel_pos_dim)
            else:
                k_dot_prod_table = torch.einsum('bnkh,lnh->nbkl', k.reshape(B, self.num_heads, k_len, self.head_dim), self.rel_pos_k_table) # (nhead, B, k_len, L * rel_pos_dim)
            k_dot_prod_table = k_dot_prod_table.reshape(self.num_heads, B, k_len, self.rel_pos_dim, self.rel_n) # (nhead, B, k_len, rel_pos_dim, L)
            
            # k_dot_prod_table # (nhead, B, k_len, rel_pos_dim, L)
            r_idx = rel_idx.unsqueeze(0).permute(0, 1, 3, 4, 2).contiguous().expand(self.num_heads, -1, -1, -1, -1) # (nhead, B, k_len, rel_pos_dim, q_len)
            attn_pos_bias_key = torch.gather(k_dot_prod_table, dim=4, index=r_idx) # (nhead, B, k_len, rel_pos_dim, q_len)
            attn_pos_bias_key = attn_pos_bias_key.sum(dim=3) # (nhead, B, k_len, q_len)
            attn_pos_bias += attn_pos_bias_key.permute(1, 0, 3, 2).reshape(B * self.num_heads, q_len, k_len) # (B*nhead, q_len, k_len)
        
        
        attn_output_weights = torch.baddbmm(
            attn_mask_float, q, k.transpose(-2, -1)
        ) # (B*nhead, q_len, k_len)
        if attn_pos_bias is not None:
            attn_output_weights += attn_pos_bias
        
        
        # softmax
        attn_output_weights = F.softmax(attn_output_weights, dim=-1)
        if self.training:
            attn_output_weights = self.dropout(attn_output_weights)
        
        # attention output
        attn_output = torch.bmm(attn_output_weights, v) # (B*nhead, q_len, v_head_dim)
        
        
        # value relative position bias
        if self.rel_pos_v_table is not None and rel_idx is not None:
            # rel_idx # (B, q_len, k_len, rel_pos_dim)
            
            # create offsets: [0, rel_n, 2*rel_n, ...]
            offsets = (torch.arange(self.rel_pos_dim, device=rel_idx.device) * self.rel_n).view(1, 1, 1, -1) # (1, 1, 1, rel_pos_dim)
                        
            # rel_pos_v_table # (L * rel_pos_dim, nhead, v_head_dim)
            # attn_output_weights # (B*nhead, q_len, k_len)
            
            # (B*nhead, q_len, k_len) -> (B, nhead, q_len, k_len)
            attn_weights_v = attn_output_weights.reshape(B, self.num_heads, q_len, k_len)
            # -> (B, nhead, q_len, k_len, rel_pos_dim)
            attn_weights_v = attn_weights_v.unsqueeze(-1).expand(-1, -1, -1, -1, self.rel_pos_dim)
            # -> (B, nhead, q_len, k_len * rel_pos_dim)
            attn_weights_v = attn_weights_v.flatten(3, 4)
            
            # r_idx # (B, q_len, k_len, rel_pos_dim) -> (B, nhead, q_len, k_len, rel_pos_dim)
            r_idx = (rel_idx + offsets).unsqueeze(1).expand(-1, self.num_heads, -1, -1, -1)
            # -> (B, nhead, q_len, k_len * rel_pos_dim)
            r_idx = r_idx.flatten(3, 4)
            
            # weights_by_rel # (B, nhead, q_len, L * rel_pos_dim)
            weights_by_rel = torch.zeros(
                B, self.num_heads, q_len, self.rel_n * self.rel_pos_dim,
                device=attn_weights_v.device, dtype=attn_weights_v.dtype
            )
            weights_by_rel.scatter_add_(-1, r_idx, attn_weights_v)
            
            # weights_by_rel # (B, nhead, q_len, L * rel_pos_dim)
            attn_output_bias_value = torch.einsum('bnql,lnh->bnqh', weights_by_rel, self.rel_pos_v_table) # (B, nhead, q_len, v_head_dim)
            attn_output += attn_output_bias_value.reshape(B * self.num_heads, q_len, self.v_head_dim) # (B*nhead, q_len, v_head_dim)
        
        
        # reshape and out projection
        attn_output = attn_output.transpose(0, 1).reshape(q_len, B, self.v_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output.transpose(0, 1).contiguous(), None