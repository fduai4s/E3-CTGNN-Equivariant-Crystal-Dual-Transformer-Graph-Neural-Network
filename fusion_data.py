"""
Fusion dataset that provides features required by both E3NN and CTGNN.
"""

from __future__ import print_function, division

import csv
import functools
import json
import os
import random
import warnings

import numpy as np
import torch
from pymatgen.core.structure import Structure
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from torch.utils.data.sampler import SubsetRandomSampler


def get_train_val_test_loader(dataset, collate_fn=default_collate, collate_fn_train=default_collate,
                              batch_size=64, train_ratio=None,
                              val_ratio=0.1, test_ratio=0.1, return_test=False,
                              num_workers=1, pin_memory=False, persistent_workers=False,
                              prefetch_factor=None, **kwargs):
    """Create train, validation, and test data loaders."""
    total_size = len(dataset)
    if kwargs['train_size'] is None:
        if train_ratio is None:
            assert val_ratio + test_ratio < 1
            train_ratio = 1 - val_ratio - test_ratio
            print(f'[Warning] train_ratio is None, using 1 - val_ratio - '
                  f'test_ratio = {train_ratio} as training data.')
        else:
            assert train_ratio + val_ratio + test_ratio <= 1
    
    indices = list(range(total_size))
    if kwargs['train_size']:
        train_size = kwargs['train_size']
    else:
        train_size = int(train_ratio * total_size)
    if kwargs['test_size']:
        test_size = kwargs['test_size']
    else:
        test_size = int(test_ratio * total_size)
    if kwargs['val_size']:
        valid_size = kwargs['val_size']
    else:
        valid_size = int(val_ratio * total_size)
    
    train_sampler = SubsetRandomSampler(indices[:train_size])
    val_sampler = SubsetRandomSampler(indices[-(valid_size + test_size):-test_size])
    if return_test:
        test_sampler = SubsetRandomSampler(indices[-test_size:])
    
    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
    }
    if num_workers > 0:
        loader_kwargs['persistent_workers'] = persistent_workers
        if prefetch_factor is not None:
            loader_kwargs['prefetch_factor'] = prefetch_factor

    train_loader = DataLoader(dataset, sampler=train_sampler,
                              collate_fn=collate_fn_train, **loader_kwargs)
    val_loader = DataLoader(dataset, sampler=val_sampler,
                            collate_fn=collate_fn, **loader_kwargs)
    if return_test:
        test_loader = DataLoader(dataset, sampler=test_sampler,
                                 collate_fn=collate_fn, **loader_kwargs)
        return train_loader, val_loader, test_loader
    else:
        return train_loader, val_loader


def collate_pool_fusion(dataset_list):
    """
    Collate function for joint E3NN and CTGNN batches.
    
    Returns:
        ctgnn_input: (atom_fea, nbr_fea, nbr_fea_idx, crystal_atom_idx)
        e3nn_input: (atom_fea, nbr_dist, nbr_vec, nbr_fea_idx, crystal_atom_idx)
        target: target value
        cif_ids: list of CIF IDs
    """
    # CTGNN data
    batch_atom_fea_ctgnn, batch_nbr_fea, batch_nbr_fea_idx = [], [], []
    # E3NN data
    batch_atom_fea_e3nn, batch_nbr_dist, batch_nbr_vec = [], [], []
    # Shared data
    crystal_atom_idx, batch_target = [], []
    batch_cif_ids = []
    base_idx = 0
    
    for i, ((atom_fea_ctgnn, nbr_fea, nbr_fea_idx, atom_fea_e3nn, nbr_dist, nbr_vec), target, cif_id) in enumerate(dataset_list):
        n_i = atom_fea_ctgnn.shape[0]
        
        # CTGNN data
        batch_atom_fea_ctgnn.append(atom_fea_ctgnn)
        batch_nbr_fea.append(nbr_fea)
        batch_nbr_fea_idx.append(nbr_fea_idx + base_idx)
        
        # E3NN data
        batch_atom_fea_e3nn.append(atom_fea_e3nn)
        batch_nbr_dist.append(nbr_dist)
        batch_nbr_vec.append(nbr_vec)
        
        # Shared data
        new_idx = torch.LongTensor(np.arange(n_i) + base_idx)
        crystal_atom_idx.append(new_idx)
        batch_target.append(target)
        batch_cif_ids.append(cif_id)
        base_idx += n_i
    
    # CTGNN input
    ctgnn_input = (
        torch.cat(batch_atom_fea_ctgnn, dim=0),
        torch.cat(batch_nbr_fea, dim=0),
        torch.cat(batch_nbr_fea_idx, dim=0),
        crystal_atom_idx
    )
    
    # E3NN input
    e3nn_input = (
        torch.cat(batch_atom_fea_e3nn, dim=0),
        torch.cat(batch_nbr_dist, dim=0),
        torch.cat(batch_nbr_vec, dim=0),
        torch.cat(batch_nbr_fea_idx, dim=0),  # shared neighbor indices
        crystal_atom_idx
    )
    
    return ctgnn_input, e3nn_input, torch.stack(batch_target, dim=0), batch_cif_ids


def collate_pool_fusion_train(dataset_list):
    """Training collate function with data augmentation."""
    # CTGNN data
    batch_atom_fea_ctgnn, batch_nbr_fea, batch_nbr_fea_idx = [], [], []
    # E3NN data
    batch_atom_fea_e3nn, batch_nbr_dist, batch_nbr_vec = [], [], []
    # Shared data
    crystal_atom_idx, batch_target = [], []
    batch_cif_ids = []
    base_idx = 0
    
    for i, ((atom_fea_ctgnn, nbr_fea, nbr_fea_idx, atom_fea_e3nn, nbr_dist, nbr_vec), target, cif_id) in enumerate(dataset_list):
        # Data augmentation
        if random.random() < 0.5:
            atom_fea_ctgnn = atom_fea_ctgnn + torch.randn_like(atom_fea_ctgnn) * 0.001
            nbr_fea = nbr_fea + torch.randn_like(nbr_fea) * 0.001
            atom_fea_e3nn = atom_fea_e3nn + torch.randn_like(atom_fea_e3nn) * 0.001
        
        n_i = atom_fea_ctgnn.shape[0]
        
        # CTGNN data
        batch_atom_fea_ctgnn.append(atom_fea_ctgnn)
        batch_nbr_fea.append(nbr_fea)
        batch_nbr_fea_idx.append(nbr_fea_idx + base_idx)
        
        # E3NN data
        batch_atom_fea_e3nn.append(atom_fea_e3nn)
        batch_nbr_dist.append(nbr_dist)
        batch_nbr_vec.append(nbr_vec)
        
        # Shared data
        new_idx = torch.LongTensor(np.arange(n_i) + base_idx)
        crystal_atom_idx.append(new_idx)
        batch_target.append(target)
        batch_cif_ids.append(cif_id)
        base_idx += n_i
    
    # CTGNN input
    ctgnn_input = (
        torch.cat(batch_atom_fea_ctgnn, dim=0),
        torch.cat(batch_nbr_fea, dim=0),
        torch.cat(batch_nbr_fea_idx, dim=0),
        crystal_atom_idx
    )
    
    # E3NN input
    e3nn_input = (
        torch.cat(batch_atom_fea_e3nn, dim=0),
        torch.cat(batch_nbr_dist, dim=0),
        torch.cat(batch_nbr_vec, dim=0),
        torch.cat(batch_nbr_fea_idx, dim=0),
        crystal_atom_idx
    )
    
    return ctgnn_input, e3nn_input, torch.stack(batch_target, dim=0), batch_cif_ids


class GaussianDistance(object):
    """Gaussian distance expansion for CTGNN."""
    def __init__(self, dmin, dmax, step, var=None):
        assert dmin < dmax
        assert dmax - dmin > step
        self.filter = np.arange(dmin, dmax + step, step)
        if var is None:
            var = step
        self.var = var

    def expand(self, distances):
        return np.exp(-(distances[..., np.newaxis] - self.filter)**2 / self.var**2)


class AngularEncoder:
    """Angular encoder for CTGNN."""
    def __init__(self, bins):
        self.bins = bins

    def encode(self, angles):
        angles = np.array(angles)
        encoded_angles = np.zeros((len(angles), self.bins), dtype=np.float32)
        bin_width = 2 * np.pi / self.bins

        for i, angle in enumerate(angles):
            encoded_bin = int(angle // bin_width)
            encoded_angles[i, encoded_bin] = 1

        return encoded_angles


class AtomInitializer(object):
    """Atom feature initializer."""
    def __init__(self, atom_types):
        self.atom_types = set(atom_types)
        self._embedding = {}

    def get_atom_fea(self, atom_type):
        assert atom_type in self.atom_types
        return self._embedding[atom_type]

    def load_state_dict(self, state_dict):
        self._embedding = state_dict
        self.atom_types = set(self._embedding.keys())
        self._decodedict = {idx: atom_type for atom_type, idx in self._embedding.items()}

    def state_dict(self):
        return self._embedding

    def decode(self, idx):
        if not hasattr(self, '_decodedict'):
            self._decodedict = {idx: atom_type for atom_type, idx in self._embedding.items()}
        return self._decodedict[idx]


class AtomCustomJSONInitializer(AtomInitializer):
    """Load atom features from a JSON file."""
    def __init__(self, elem_embedding_file):
        with open(elem_embedding_file) as f:
            elem_embedding = json.load(f)
        elem_embedding = {int(key): value for key, value in elem_embedding.items()}
        atom_types = set(elem_embedding.keys())
        super(AtomCustomJSONInitializer, self).__init__(atom_types)
        for key, value in elem_embedding.items():
            self._embedding[key] = np.array(value, dtype=float)


def angle_between_sites(v1, v2):
    """Compute the angle between two vectors."""
    dot_product = np.dot(v1, v2)
    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm_product == 0:
        return 0
    angle = np.arccos(np.clip(dot_product / norm_product, -1.0, 1.0))
    return angle


class FusionCIFData(Dataset):
    """
    Fusion dataset that provides features required by both E3NN and CTGNN.
    
    Returns:
        CTGNN features: (atom_fea_ctgnn, nbr_fea, nbr_fea_idx)
        E3NN features: (atom_fea_e3nn, nbr_dist, nbr_vec)
        target: target value
        cif_id: CIF ID
    """
    
    def __init__(self, root_dir, max_num_nbr=12, radius=8.0, dmin=0, step=0.4, bins=32,
                 random_seed=42, cache=False, cache_dir=None):
        self.root_dir = root_dir
        self.max_num_nbr = max_num_nbr
        self.radius = radius
        
        # Validate input directory
        assert os.path.exists(root_dir), 'root_dir does not exist!'
        id_prop_file = os.path.join(self.root_dir, 'id_prop.csv')
        assert os.path.exists(id_prop_file), 'id_prop.csv does not exist!'
        
        # Load metadata
        with open(id_prop_file) as f:
            reader = csv.reader(f)
            self.id_prop_data = [row for row in reader]
        random.seed(random_seed)
        random.shuffle(self.id_prop_data)
        
        # Initialize atom features
        atom_init_file = os.path.join(self.root_dir, 'atom_init.json')
        assert os.path.exists(atom_init_file), 'atom_init.json does not exist!'
        self.ari = AtomCustomJSONInitializer(atom_init_file)
        
        # CTGNN feature encoders
        self.gdf = GaussianDistance(dmin=dmin, dmax=self.radius, step=step)
        self.angular_encoder = AngularEncoder(bins)
        
        # Cache settings
        self.use_cache = cache
        self.cache_dir = cache_dir or os.path.join(self.root_dir, 'cache_fusion')
        if self.use_cache:
            os.makedirs(self.cache_dir, exist_ok=True)
    
    def __len__(self):
        return len(self.id_prop_data)
    
    @functools.lru_cache(maxsize=None)
    def __getitem__(self, idx):
        cif_id, target = self.id_prop_data[idx]
        
        # Check cache
        if self.use_cache:
            cache_path = os.path.join(self.cache_dir, f'{cif_id}.pt')
            if os.path.exists(cache_path):
                cached = torch.load(cache_path)
                return (
                    cached['atom_fea_ctgnn'], cached['nbr_fea'], cached['nbr_fea_idx'],
                    cached['atom_fea_e3nn'], cached['nbr_dist'], cached['nbr_vec']
                ), cached['target'], cached['cif_id']
        
        # Load crystal structure
        crystal = Structure.from_file(os.path.join(self.root_dir, cif_id + '.cif'))
        
        # Atom features shared by both models
        atom_fea = np.vstack([self.ari.get_atom_fea(crystal[i].specie.number) 
                              for i in range(len(crystal))])
        
        # Get neighbors
        all_nbrs = crystal.get_all_neighbors(self.radius, include_index=True)
        all_nbrs = [sorted(nbrs, key=lambda x: x[1]) for nbrs in all_nbrs]
        
        # Initialize feature lists
        nbr_fea_idx = []
        nbr_fea_dist = []  # raw distances
        nbr_fea_vec = []   # relative vectors for E3NN
        angle_fea_x, angle_fea_y, angle_fea_z = [], [], []  # angles for CTGNN
        
        for atom_idx, nbr in enumerate(all_nbrs):
            atom = crystal[atom_idx]
            
            if len(nbr) < self.max_num_nbr:
                warnings.warn(f'{cif_id} not find enough neighbors to build graph. '
                            f'If it happens frequently, consider increase radius.')
                # Padding
                nbr_fill = nbr + [None] * (self.max_num_nbr - len(nbr))
            else:
                nbr_fill = nbr[:self.max_num_nbr]
            
            # Process each neighbor
            atom_nbr_idx = []
            atom_nbr_dist = []
            atom_nbr_vec = []
            angles_x, angles_y, angles_z = [], [], []
            
            for n in nbr_fill:
                if n is None:
                    # Padding
                    atom_nbr_idx.append(0)
                    atom_nbr_dist.append(self.radius + 1.0)
                    atom_nbr_vec.append([0.0, 0.0, 0.0])
                    angles_x.append(0)
                    angles_y.append(0)
                    angles_z.append(0)
                else:
                    # Real neighbor
                    atom_nbr_idx.append(n[2])  # neighbor index
                    atom_nbr_dist.append(n[1])  # distance
                    vec = n[0].coords - atom.coords  # relative vector
                    atom_nbr_vec.append(vec.tolist())
                    
                    # Compute angles
                    angle_x = angle_between_sites(np.array([1, 0, 0]), vec)
                    angle_y = angle_between_sites(np.array([0, 1, 0]), vec)
                    angle_z = angle_between_sites(np.array([0, 0, 1]), vec)
                    angles_x.append(angle_x)
                    angles_y.append(angle_y)
                    angles_z.append(angle_z)
            
            nbr_fea_idx.append(atom_nbr_idx)
            nbr_fea_dist.append(atom_nbr_dist)
            nbr_fea_vec.append(atom_nbr_vec)
            angle_fea_x.append(self.angular_encoder.encode(angles_x))
            angle_fea_y.append(self.angular_encoder.encode(angles_y))
            angle_fea_z.append(self.angular_encoder.encode(angles_z))
        
        # Convert to NumPy arrays
        nbr_fea_idx = np.array(nbr_fea_idx)
        nbr_fea_dist = np.array(nbr_fea_dist)
        nbr_fea_vec = np.array(nbr_fea_vec)
        angle_fea_x = np.array(angle_fea_x)
        angle_fea_y = np.array(angle_fea_y)
        angle_fea_z = np.array(angle_fea_z)
        
        # CTGNN features: distance RBF expansion plus angular encoding
        nbr_fea_dist_encoded = self.gdf.expand(nbr_fea_dist)  # [N, 12, 80]
        angle_fea = np.concatenate([angle_fea_x, angle_fea_y, angle_fea_z], axis=2)  # [N, 12, 96]
        nbr_fea_ctgnn = np.concatenate([nbr_fea_dist_encoded, angle_fea], axis=2)  # [N, 12, 176]
        
        # Convert to tensors
        atom_fea_ctgnn = torch.Tensor(atom_fea)
        atom_fea_e3nn = torch.Tensor(atom_fea)  # Both models use the same atom features
        nbr_fea_ctgnn = torch.Tensor(nbr_fea_ctgnn)
        nbr_fea_idx = torch.LongTensor(nbr_fea_idx)
        nbr_dist = torch.Tensor(nbr_fea_dist)
        nbr_vec = torch.Tensor(nbr_fea_vec)
        target = torch.Tensor([float(target)])
        
        # Save cache
        if self.use_cache:
            torch.save({
                'atom_fea_ctgnn': atom_fea_ctgnn,
                'nbr_fea': nbr_fea_ctgnn,
                'nbr_fea_idx': nbr_fea_idx,
                'atom_fea_e3nn': atom_fea_e3nn,
                'nbr_dist': nbr_dist,
                'nbr_vec': nbr_vec,
                'target': target,
                'cif_id': cif_id,
            }, cache_path)
        
        return (atom_fea_ctgnn, nbr_fea_ctgnn, nbr_fea_idx, 
                atom_fea_e3nn, nbr_dist, nbr_vec), target, cif_id
