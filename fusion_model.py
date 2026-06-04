"""
E3NN + CTGNN fusion model
Concatenate crystal-level E3NN and CTGNN features and predict with an MLP.
"""

from __future__ import print_function, division

import torch
import torch.nn as nn
from e3nn import o3
from e3nn.nn import FullyConnectedNet

# Import E3NN components
try:
    from .e3nnmodel import RadialBasisNetwork, E3ConvLayer
except ImportError:
    from e3nnmodel import RadialBasisNetwork, E3ConvLayer

# Import CTGNN components
try:
    from .model import Transformer, TransformerLayer, ConvLayer
except ImportError:
    from model import Transformer, TransformerLayer, ConvLayer


class E3NN_Encoder(nn.Module):
    """
    E3NN encoder for crystal-level features without the final prediction head.
    """
    def __init__(self, orig_atom_fea_len, atom_fea_len=64, n_conv=3, h_fea_len=128, n_h=1,
                 lmax=2, num_radial=32, cutoff=8.0):
        super().__init__()
        
        # E3-equivariant representations
        irreps_in = o3.Irreps(f"{orig_atom_fea_len}x0e")
        irreps_mid = o3.Irreps(f"{atom_fea_len//2}x0e + {atom_fea_len//2}x1o")
        irreps_out = o3.Irreps(f"{atom_fea_len}x0e")
        
        # Embedding layer
        self.embedding = o3.Linear(irreps_in, o3.Irreps(f"{atom_fea_len}x0e"))
        
        # E3 convolution layers
        self.convs = nn.ModuleList()
        irreps = o3.Irreps(f"{atom_fea_len}x0e")
        for i in range(n_conv):
            if i == n_conv - 1:
                out_irreps = irreps_out
            else:
                out_irreps = irreps_mid
            self.convs.append(E3ConvLayer(irreps, out_irreps, lmax, num_radial, cutoff))
            irreps = out_irreps
        
        # Pooling
        self.pool = lambda x, crystal_atom_idx: torch.stack([
            torch.mean(x[idx], dim=0) for idx in crystal_atom_idx
        ])
        
        # Post-pooling layers
        self.post_pool = nn.Sequential(
            nn.Linear(irreps_out.dim, h_fea_len),
            nn.Softplus(),
        )
        
        if n_h > 1:
            hidden_layers = []
            for _ in range(n_h - 1):
                hidden_layers.append(nn.Linear(h_fea_len, h_fea_len))
                hidden_layers.append(nn.Softplus())
            self.hidden = nn.Sequential(*hidden_layers)
        else:
            self.hidden = nn.Identity()
        
        self.output_dim = h_fea_len
    
    def forward(self, atom_fea, nbr_dist, nbr_vec, nbr_fea_idx, crystal_atom_idx):
        """
        Args:
            atom_fea: [N, orig_atom_fea_len]
            nbr_dist: [N, M]
            nbr_vec: [N, M, 3]
            nbr_fea_idx: [N, M]
            crystal_atom_idx: List[Tensor]
        
        Returns:
            crys_fea: [batch_size, h_fea_len] crystal-level features
        """
        # Embedding
        x = self.embedding(atom_fea)
        
        # E3 convolutions
        for conv in self.convs:
            x = conv(x, nbr_vec, nbr_dist, nbr_fea_idx)
        
        # Pooling
        crys_fea = self.pool(x, crystal_atom_idx)
        
        # Post-processing
        crys_fea = self.post_pool(crys_fea)
        crys_fea = self.hidden(crys_fea)
        
        return crys_fea


class CTGNN_Encoder(nn.Module):
    """
    CTGNN encoder for crystal-level features without the final prediction head.
    """
    def __init__(self, orig_atom_fea_len, nbr_fea_len, atom_fea_len=128, n_conv=5, 
                 h_fea_len=128, n_h=3, classification=False):
        super().__init__()
        self.classification = classification
        
        # Embedding layer
        self.embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        
        # Convolution layers
        self.convs = nn.ModuleList([
            ConvLayer(atom_fea_len=atom_fea_len, nbr_fea_len=nbr_fea_len) 
            for _ in range(n_conv)
        ])
        
        # Fully connected layers after pooling
        self.conv_to_fc = nn.Linear(atom_fea_len, h_fea_len)
        self.conv_to_fc_softplus = nn.Softplus()
        
        # Additional fully connected layers
        if n_h > 1:
            self.fcs = nn.ModuleList([nn.Linear(h_fea_len, h_fea_len) for _ in range(n_h - 1)])
            self.softpluses = nn.ModuleList([nn.Softplus() for _ in range(n_h - 1)])
        
        if self.classification:
            self.dropout = nn.Dropout()
        
        self.output_dim = h_fea_len
    
    def forward(self, atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx):
        """
        Args:
            atom_fea: [N, orig_atom_fea_len]
            nbr_fea: [N, M, nbr_fea_len]
            nbr_fea_idx: [N, M]
            crystal_atom_idx: List[Tensor]
        
        Returns:
            crys_fea: [batch_size, h_fea_len] crystal-level features
        """
        # Embedding
        atom_fea = self.embedding(atom_fea)
        
        # Convolution layers
        for conv_func in self.convs:
            atom_fea = conv_func(atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        
        # Pooling
        crys_fea = self.pooling(atom_fea, crystal_atom_idx)
        
        # Fully connected layers
        crys_fea = self.conv_to_fc(self.conv_to_fc_softplus(crys_fea))
        crys_fea = self.conv_to_fc_softplus(crys_fea)
        
        if self.classification:
            crys_fea = self.dropout(crys_fea)
        
        if hasattr(self, 'fcs') and hasattr(self, 'softpluses'):
            for fc, softplus in zip(self.fcs, self.softpluses):
                crys_fea = softplus(fc(crys_fea))
        
        return crys_fea
    
    def pooling(self, atom_fea, crystal_atom_idx):
        """Mean pooling"""
        assert sum([len(idx_map) for idx_map in crystal_atom_idx]) == atom_fea.size(0)
        summed_fea = [
            torch.mean(atom_fea[idx_map], dim=0, keepdim=True) 
            for idx_map in crystal_atom_idx
        ]
        return torch.cat(summed_fea, dim=0)


class FusionMLP(nn.Module):
    """
    Fusion MLP that concatenates E3NN and CTGNN features before prediction.
    """
    def __init__(self, e3nn_dim, ctgnn_dim, hidden_dims=[256, 128], dropout=0.1, classification=False):
        """
        Args:
            e3nn_dim: E3NN feature dimension
            ctgnn_dim: CTGNN feature dimension
            hidden_dims: hidden layer dimensions
            dropout: dropout probability
            classification: whether this is a classification task
        """
        super().__init__()
        self.classification = classification
        
        # Build the MLP
        layers = []
        input_dim = e3nn_dim + ctgnn_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Softplus())
            layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim
        
        self.mlp = nn.Sequential(*layers)
        
        # Output layer
        if classification:
            self.fc_out = nn.Linear(input_dim, 2)
            self.logsoftmax = nn.LogSoftmax(dim=1)
        else:
            self.fc_out = nn.Linear(input_dim, 1)
    
    def forward(self, e3nn_fea, ctgnn_fea):
        """
        Args:
            e3nn_fea: [batch_size, e3nn_dim]
            ctgnn_fea: [batch_size, ctgnn_dim]
        
        Returns:
            out: [batch_size, 1] or [batch_size, 2]
        """
        # Concatenate features
        fused_fea = torch.cat([e3nn_fea, ctgnn_fea], dim=1)
        
        # MLP
        fused_fea = self.mlp(fused_fea)
        
        # Output
        out = self.fc_out(fused_fea)
        
        if self.classification:
            out = self.logsoftmax(out)
        
        return out


class E3NN_CTGNN_Fusion(nn.Module):
    """
    E3NN + CTGNN fusion model
    
    Architecture:
        CIF → E3NN_Encoder → [batch, 128]
                                            ↓ concat
        CIF → CTGNN_Encoder → [batch, 128]
                                            ↓
                                    FusionMLP → [batch, 1]
    """
    def __init__(self, 
                 orig_atom_fea_len=92,
                 nbr_fea_len=176,
                 # E3NN parameters
                 e3nn_atom_fea_len=64,
                 e3nn_n_conv=3,
                 e3nn_h_fea_len=128,
                 e3nn_n_h=1,
                 e3nn_lmax=2,
                 e3nn_num_radial=32,
                 e3nn_cutoff=8.0,
                 # CTGNN parameters
                 ctgnn_atom_fea_len=128,
                 ctgnn_n_conv=5,
                 ctgnn_h_fea_len=128,
                 ctgnn_n_h=3,
                 # Fusion MLP parameters
                 fusion_hidden_dims=[256, 128],
                 fusion_dropout=0.1,
                 # Task type
                 classification=False):
        """
        Args:
            orig_atom_fea_len: original atom feature dimension
            nbr_fea_len: CTGNN neighbor feature dimension
            
            E3NN parameters:
                e3nn_atom_fea_len: E3NN hidden atom feature dimension
                e3nn_n_conv: number of E3NN convolution layers
                e3nn_h_fea_len: E3NN crystal feature dimension
                e3nn_n_h: number of E3NN fully connected layers
                e3nn_lmax: maximum spherical harmonic degree
                e3nn_num_radial: number of radial basis functions
                e3nn_cutoff: cutoff radius
            
            CTGNN parameters:
                ctgnn_atom_fea_len: CTGNN hidden atom feature dimension
                ctgnn_n_conv: number of CTGNN convolution layers
                ctgnn_h_fea_len: CTGNN crystal feature dimension
                ctgnn_n_h: number of CTGNN fully connected layers
            
            Fusion MLP parameters:
                fusion_hidden_dims: fusion MLP hidden layer dimensions
                fusion_dropout: dropout probability
            
            classification: whether this is a classification task
        """
        super().__init__()
        self.classification = classification
        
        # E3NN encoder
        self.e3nn_encoder = E3NN_Encoder(
            orig_atom_fea_len=orig_atom_fea_len,
            atom_fea_len=e3nn_atom_fea_len,
            n_conv=e3nn_n_conv,
            h_fea_len=e3nn_h_fea_len,
            n_h=e3nn_n_h,
            lmax=e3nn_lmax,
            num_radial=e3nn_num_radial,
            cutoff=e3nn_cutoff
        )
        
        # CTGNN encoder
        self.ctgnn_encoder = CTGNN_Encoder(
            orig_atom_fea_len=orig_atom_fea_len,
            nbr_fea_len=nbr_fea_len,
            atom_fea_len=ctgnn_atom_fea_len,
            n_conv=ctgnn_n_conv,
            h_fea_len=ctgnn_h_fea_len,
            n_h=ctgnn_n_h,
            classification=classification
        )
        
        # Fusion MLP
        self.fusion_mlp = FusionMLP(
            e3nn_dim=self.e3nn_encoder.output_dim,
            ctgnn_dim=self.ctgnn_encoder.output_dim,
            hidden_dims=fusion_hidden_dims,
            dropout=fusion_dropout,
            classification=classification
        )
    
    def forward(self, ctgnn_input, e3nn_input):
        """
        Args:
            ctgnn_input: (atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
            e3nn_input: (atom_fea, nbr_dist, nbr_vec, nbr_fea_idx, crystal_atom_idx)
        
        Returns:
            out: [batch_size, 1] or [batch_size, 2]
        """
        # Unpack inputs
        atom_fea_ctgnn, nbr_fea, nbr_fea_idx_ctgnn, crystal_atom_idx_ctgnn = ctgnn_input
        atom_fea_e3nn, nbr_dist, nbr_vec, nbr_fea_idx_e3nn, crystal_atom_idx_e3nn = e3nn_input
        
        # E3NN encoding
        e3nn_fea = self.e3nn_encoder(
            atom_fea_e3nn, nbr_dist, nbr_vec, nbr_fea_idx_e3nn, crystal_atom_idx_e3nn
        )
        
        # CTGNN encoding
        ctgnn_fea = self.ctgnn_encoder(
            atom_fea_ctgnn, nbr_fea, nbr_fea_idx_ctgnn, crystal_atom_idx_ctgnn
        )
        
        # Fusion output
        out = self.fusion_mlp(e3nn_fea, ctgnn_fea)
        
        return out
    
    def get_features(self, ctgnn_input, e3nn_input):
        """
        Return pre-fusion features for visualization and analysis.
        
        Returns:
            e3nn_fea: [batch_size, e3nn_h_fea_len]
            ctgnn_fea: [batch_size, ctgnn_h_fea_len]
        """
        # Unpack inputs
        atom_fea_ctgnn, nbr_fea, nbr_fea_idx_ctgnn, crystal_atom_idx_ctgnn = ctgnn_input
        atom_fea_e3nn, nbr_dist, nbr_vec, nbr_fea_idx_e3nn, crystal_atom_idx_e3nn = e3nn_input
        
        # E3NN encoding
        e3nn_fea = self.e3nn_encoder(
            atom_fea_e3nn, nbr_dist, nbr_vec, nbr_fea_idx_e3nn, crystal_atom_idx_e3nn
        )
        
        # CTGNN encoding
        ctgnn_fea = self.ctgnn_encoder(
            atom_fea_ctgnn, nbr_fea, nbr_fea_idx_ctgnn, crystal_atom_idx_ctgnn
        )
        
        return e3nn_fea, ctgnn_fea
