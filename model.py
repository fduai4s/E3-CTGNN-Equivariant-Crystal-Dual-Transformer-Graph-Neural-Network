from __future__ import print_function, division

import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, d_model, nhead=4, dim_feedforward=384, dropout=0.2, num_layers=2):
        super(Transformer, self).__init__()
        self.layers = nn.ModuleList([TransformerLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src):
        for i, layer in enumerate(self.layers):
            src = layer(src)
        return src

    def save_layer_attn_weights(self, layer_num):
        if 0 <= layer_num < self.num_layers:
            self.layers[layer_num].save_attn_weights(layer_num)
        else:
            raise ValueError(f"Layer number {layer_num} is out of range.")


class TransformerLayer(nn.Module):
    def __init__(self, d_model, nhead=4, dim_feedforward=1024, dropout=0.1):
        super(TransformerLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.attn_weights = None
        self.raw_attn_weights = None

    def forward(self, src):
        attn_output, attn_weights = self.self_attn(src, src, src)
        self.attn_weights = attn_weights  # Store attention weights after softmax.
        src = src + self.dropout1(attn_output)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.linear1(src)))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def save_attn_weights(self, layer_num):
        if self.attn_weights is not None:
            torch.save(self.attn_weights, f'attn_weights_layer_{layer_num}.pt')


class ConvLayer(nn.Module):
    def __init__(self, atom_fea_len, nbr_fea_len):
        super(ConvLayer, self).__init__()
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        nbr_d_model = atom_fea_len + nbr_fea_len
        nbr_nhead = 3 if nbr_d_model % 3 == 0 else 1
        self.transformer_layer_atom = Transformer(atom_fea_len, num_layers=1)
        self.transformer_layer_atom_nbr = Transformer(nbr_d_model, nhead=nbr_nhead, num_layers=1)
        self.fc_full = nn.Linear(atom_fea_len * 2 + nbr_fea_len, 2 * self.atom_fea_len)
        self.sigmoid = nn.Sigmoid()
        self.softplus1 = nn.Softplus()
        self.bn1 = nn.BatchNorm1d(2 * self.atom_fea_len)
        self.bn2 = nn.BatchNorm1d(self.atom_fea_len)
        self.ln1 = nn.LayerNorm(2 * self.atom_fea_len)
        self.ln2 = nn.LayerNorm(self.atom_fea_len)
        self.softplus2 = nn.Softplus()

    def forward(self, atom_in_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx):
        N, M = nbr_fea_idx.shape
        atom_nbr_fea = atom_in_fea[nbr_fea_idx, :]
        atom_batches = [atom_in_fea[idx_map] for idx_map in crystal_atom_idx]
        batch_lengths = [len(idx_map) for idx_map in crystal_atom_idx]
        atom_batches_padded = nn.utils.rnn.pad_sequence(atom_batches)
        atom_batches_transformed = self.transformer_layer_atom(atom_batches_padded)
        atom_batches_transformed = atom_batches_transformed.permute(1, 0, 2)
        atom_batches_transformed_list = [atom_batches_transformed[i, :batch_lengths[i], :] for i in range(len(batch_lengths))]
        atom_in_fea = torch.cat(atom_batches_transformed_list)
        nbr_fea_input = torch.cat([atom_nbr_fea, nbr_fea], dim=2)
        nbr_fea_transformed = self.transformer_layer_atom_nbr(nbr_fea_input.permute(1, 0, 2))
        nbr_fea_transformed = nbr_fea_transformed.permute(1, 0, 2)
        total_nbr_fea = torch.cat(
            [atom_in_fea.unsqueeze(1).expand(N, M, self.atom_fea_len), nbr_fea_transformed], dim=2)
        total_gated_fea = self.fc_full(total_nbr_fea)
        total_gated_fea = self.bn1(total_gated_fea.view(-1, self.atom_fea_len * 2)).view(N, M, self.atom_fea_len * 2)
        nbr_filter, nbr_core = total_gated_fea.chunk(2, dim=2)
        nbr_filter = self.sigmoid(nbr_filter)
        nbr_core = self.softplus1(nbr_core)
        nbr_sumed = torch.sum(nbr_filter * nbr_core, dim=1)
        nbr_sumed = self.bn2(nbr_sumed)
        out = self.softplus2(atom_in_fea + nbr_sumed)
        return out

    def save_transformer_layer_attn_weights(self, layer_num):
        self.transformer_layer_atom.save_layer_attn_weights(layer_num)


class CrystalGraphConvNet(nn.Module):
    def __init__(self, orig_atom_fea_len, nbr_fea_len, atom_fea_len=64, n_conv=3, h_fea_len=128, n_h=1,
                 classification=False):
        super(CrystalGraphConvNet, self).__init__()
        self.classification = classification
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        self.convs = nn.ModuleList([ConvLayer(atom_fea_len=atom_fea_len, nbr_fea_len=nbr_fea_len) for _ in range(n_conv)])
        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        self.conv_to_fc_softplus = nn.Softplus()
        self.trans_atom = Transformer(h_fea_len, num_layers=2)
        if n_h > 1:
            self.fcs = nn.ModuleList([nn.Linear(h_fea_len, h_fea_len) for _ in range(n_h - 1)])
            self.softpluses = nn.ModuleList([nn.Softplus() for _ in range(n_h - 1)])
        if self.classification:
            self.fc_out = nn.Linear(h_fea_len, 2)
        else:
            self.fc_out = nn.Linear(h_fea_len, 1)
        if self.classification:
            self.logsoftmax = nn.LogSoftmax(dim=1)
            self.dropout = nn.Dropout()

    def forward(self, atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx):
        atom_fea = self.embedding(atom_fea)
        for conv_func in self.convs:
            atom_fea = conv_func(atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        crys_fea = self.pooling(atom_fea, crystal_atom_idx)
        crys_fea = self.conv_to_fc(self.conv_to_fc_softplus(crys_fea))
        crys_fea = self.conv_to_fc_softplus(crys_fea)
        if self.classification:
            crys_fea = self.dropout(crys_fea)
        if hasattr(self, 'fcs') and hasattr(self, 'softpluses'):
            for fc, softplus in zip(self.fcs, self.softpluses):
                crys_fea = softplus(fc(crys_fea))
        out = self.fc_out(crys_fea)
        if self.classification:
            out = self.logsoftmax(out)
        return out

    def pooling(self, atom_fea, crystal_atom_idx):
        assert sum([len(idx_map) for idx_map in crystal_atom_idx]) == atom_fea.data.shape[0]
        summed_fea = [torch.mean(atom_fea[idx_map], dim=0, keepdim=True) for idx_map in crystal_atom_idx]
        return torch.cat(summed_fea, dim=0)

    def save_transformer_layer_attn_weights(self, conv_layer_num, transformer_layer_num):
        if 0 <= conv_layer_num < len(self.convs):
            self.convs[conv_layer_num].save_transformer_layer_attn_weights(transformer_layer_num)
        else:
            raise ValueError(f"Conv layer number {conv_layer_num} is out of range.")


def nearest_multiple(m, n):
    lower = (m // n) * n
    upper = lower + n

    if abs(m - lower) < abs(m - upper):
        return lower
    else:
        return upper
