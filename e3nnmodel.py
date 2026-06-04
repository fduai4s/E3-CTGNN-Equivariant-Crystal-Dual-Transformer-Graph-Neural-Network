from __future__ import print_function, division

import torch
import torch.nn as nn
import e3nn
from e3nn import o3
from e3nn.nn import FullyConnectedNet

# Map distances to tensor-product weights with a small fully connected network.
class RadialBasisNetwork(nn.Module):
    def __init__(self, num_radial, hidden_dim=64):
        super().__init__()
        self.num_radial = num_radial
        self.net = FullyConnectedNet(
            [1, hidden_dim, hidden_dim, num_radial],
            act=torch.nn.functional.silu
        )

    def forward(self, dist):
        return self.net(dist)

# E3 convolution layer
class E3ConvLayer(nn.Module):
    def __init__(self, irreps_in, irreps_out, lmax=2, num_radial=32, cutoff=8.0):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        self.irreps_out = o3.Irreps(irreps_out)
        self.cutoff = cutoff
        
        # Convert relative vectors to spherical harmonics.
        self.sh = o3.SphericalHarmonics(
            o3.Irreps.spherical_harmonics(lmax),
            normalize=True,
            normalization='component'
        )
        
        self.radial_net = RadialBasisNetwork(num_radial)

        tp = o3.FullyConnectedTensorProduct(
            self.irreps_in,
            self.sh.irreps_out,
            self.irreps_out,
            internal_weights=False,   # external weights
            shared_weights=False   # independent weights per edge
        )
        self.tp = tp
        self.weight_net = FullyConnectedNet(
            [num_radial, 64, tp.weight_numel],
            act=torch.nn.functional.silu
        )
        self.self_linear = o3.Linear(self.irreps_in, self.irreps_out)   # map self features to the output representation

    def forward(self, x, nbr_vec, nbr_dist, nbr_idx):
        N, M = nbr_vec.shape[:2]   # N: atoms in the batch, M: maximum neighbors per atom

        vec = nbr_vec.view(-1, 3)
        dist = nbr_dist.view(-1, 1)
        dist_norm = dist / self.cutoff   # normalize distances

        sh = self.sh(vec)
        radial = self.radial_net(dist_norm)
        weight = self.weight_net(radial)

        src = x[nbr_idx]
        src = src.view(-1, self.irreps_in.dim)

        message = self.tp(src, sh, weight)   # compute edge messages
        message = message.view(N, M, -1).sum(dim=1)   # aggregate neighbor messages
        self_out = self.self_linear(x)
        return message + self_out


class E3CrystalGraphConvNet(nn.Module):
    def __init__(self, orig_atom_fea_len,   # input atom feature dimension
                 atom_fea_len=64, n_conv=3, h_fea_len=128, n_h=1,   # hidden atom feature dimension
                 lmax=2, num_radial=32, cutoff=8.0):
        super().__init__()
        irreps_in = o3.Irreps(f"{orig_atom_fea_len}x0e")
        irreps_mid = o3.Irreps(f"{atom_fea_len//2}x0e + {atom_fea_len//2}x1o")
        irreps_out = o3.Irreps(f"{atom_fea_len}x0e")

        self.embedding = o3.Linear(irreps_in, o3.Irreps(f"{atom_fea_len}x0e"))

        self.convs = nn.ModuleList()
        irreps = o3.Irreps(f"{atom_fea_len}x0e")
        for i in range(n_conv):
            if i == n_conv - 1:
                out_irreps = irreps_out
            else:
                out_irreps = irreps_mid
            self.convs.append(E3ConvLayer(irreps, out_irreps, lmax, num_radial, cutoff))
            irreps = out_irreps
        
        # Mean pooling
        self.pool = lambda x, crystal_atom_idx: torch.stack([
            torch.mean(x[idx], dim=0) for idx in crystal_atom_idx
        ])

        # Fully connected layers for scalar features after convolution.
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

        # Final prediction layer
        self.fc_out = nn.Linear(h_fea_len, 1)

    def forward(self, atom_fea, nbr_dist, nbr_vec, nbr_fea_idx, crystal_atom_idx):
        x = self.embedding(atom_fea)   # project atom features to the hidden representation

        for conv in self.convs:
            x = conv(x, nbr_vec, nbr_dist, nbr_fea_idx)

        crys_fea = self.pool(x, crystal_atom_idx)
        crys_fea = self.post_pool(crys_fea)
        crys_fea = self.hidden(crys_fea)
        out = self.fc_out(crys_fea)
        return out
