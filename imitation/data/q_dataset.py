"""
Dataset class for Q-function training with Monte Carlo returns.
Loads rollout data and computes returns for successful episodes.
"""
import os
import h5py
from tqdm import tqdm
import numpy as np
from copy import deepcopy
from contextlib import contextmanager

import torch.utils.data

from imitation.utils.general_utils import AttrDict
from imitation.utils.obs_utils import process_obs_dict


class QDataset(torch.utils.data.Dataset):
    """
    Dataset for Q-function training.
    Loads rollout data, filters successful episodes (terminal reward = 1.0),
    and computes Monte Carlo returns.
    """
    SPLIT = AttrDict(train=0.95, val=0.05)

    def __init__(
        self,
        data_paths,
        obs_keys_to_modality,
        action_horizon=1,
        discount_factor=1.0,
        obs_keys_to_normalize={},
        split='train',
        filter_successful_only=True,
        terminal_reward_key='terminated',
        reward_key='reward',
    ):
        """
        Args:
            data_paths: list of paths to HDF5 files
            obs_keys_to_modality: dict mapping observation keys to modalities
            action_horizon: number of action steps to use (default: 1)
            discount_factor: discount factor for return computation (default: 1.0)
            obs_keys_to_normalize: dict of observation keys to normalize
            split: 'train' or 'val'
            filter_successful_only: if True, only use episodes with terminal reward = 1.0
            terminal_reward_key: key in HDF5 for terminal rewards (default: 'terminated')
            reward_key: key in HDF5 for step rewards (default: 'reward')
        """
        super(QDataset, self).__init__()

        assert isinstance(data_paths, list), "data_paths must be a list of paths"

        self.hdf5_paths = [os.path.expanduser(hdf5_pth) for hdf5_pth in data_paths]
        self.hdf5_use_swmr = True
        self._hdf5_files = None
        self.split = split
        self.action_horizon = action_horizon
        self.discount_factor = discount_factor
        self.filter_successful_only = filter_successful_only
        self.terminal_reward_key = terminal_reward_key
        self.reward_key = reward_key

        # get all keys that needs to be fetched
        self.obs_keys = tuple(obs_keys_to_modality.keys())
        self.obs_keys_to_modality = obs_keys_to_modality

        self.load_demo_info()
        self.compute_returns()

        # maybe prepare for observation normalization
        self.normalization_stats = self.compute_normalization_stats(list(obs_keys_to_normalize.keys()))

        self.close_and_delete_hdf5_handle()

    @contextmanager
    def hdf5_files(self):
        """
        Context manager for HDF5 file access.
        """
        files = []
        try:
            for path in self.hdf5_paths:
                files.append(h5py.File(path, 'r', swmr=self.hdf5_use_swmr))
            yield files
        finally:
            for f in files:
                try:
                    f.close()
                except:
                    pass

    def load_demo_info(self):
        """Load demo information and filter successful episodes."""
        self.demos = []
        self.successful_demos = []
        
        with self.hdf5_files() as files:
            for file_idx, hdf5_file in enumerate(files):
                demo_keys = list(hdf5_file["data"].keys())
                self.demos.append(demo_keys)
                
                # Filter successful episodes
                if self.filter_successful_only:
                    successful = []
                    for demo_key in demo_keys:
                        demo_path = f"data/{demo_key}"
                        if self.terminal_reward_key in hdf5_file[demo_path]:
                            terminal_rewards = hdf5_file[f"{demo_path}/{self.terminal_reward_key}"][:]
                            # Check if episode ends with terminal reward = 1.0
                            if len(terminal_rewards) > 0 and terminal_rewards[-1] == 1.0:
                                successful.append(demo_key)
                    self.successful_demos.append(successful)
                else:
                    self.successful_demos.append(demo_keys)

    def compute_returns(self):
        """
        Compute Monte Carlo returns for all (state, action) pairs.
        Stores: obs, action, return for each transition.
        """
        self.data = []
        
        with self.hdf5_files() as files:
            for file_idx, hdf5_file in enumerate(files):
                demos_to_use = self.successful_demos[file_idx]
                
                print(f"Computing returns for {len(demos_to_use)} episodes in file {file_idx}...")
                
                for demo_key in tqdm(demos_to_use, desc=f"Processing {self.split} episodes"):
                    demo_path = f"data/{demo_key}"
                    
                    # Load episode data
                    actions = hdf5_file[f"{demo_path}/actions"][:]  # (T, action_dim) or (T, action_horizon, action_dim)
                    rewards = hdf5_file[f"{demo_path}/{self.reward_key}"][:]  # (T,)
                    
                    # Load observations
                    obs_dict = {}
                    for obs_key in self.obs_keys:
                        obs_path = f"{demo_path}/obs/{obs_key}"
                        if obs_path in hdf5_file:
                            obs_dict[obs_key] = hdf5_file[obs_path][:]  # (T, ...)
                    
                    T = len(rewards)
                    
                    # Compute returns: G_t = sum_{k=t}^{T-1} γ^{k-t} * r_k
                    # For discount_factor=1.0: G_t = sum_{k=t}^{T-1} r_k
                    returns = np.zeros(T)
                    for t in range(T):
                        # Sum of future rewards
                        future_rewards = rewards[t:]
                        returns[t] = np.sum(future_rewards * (self.discount_factor ** np.arange(len(future_rewards))))
                    
                    # Create data points for each timestep
                    for t in range(T):
                        # Get observation at timestep t
                        obs_t = {k: obs_dict[k][t] for k in self.obs_keys}
                        # TODO: Make this systematic. CHW to HWC
                        obs_t["external_sensor0_rgb"] = obs_t["external_sensor0_rgb"].transpose(1, 2, 0)
                        
                        # Get action(s) at timestep t
                        if len(actions.shape) == 2:
                            # (T, action_dim) -> single action
                            action_t = actions[t]
                        else:
                            # (T, action_horizon, action_dim) -> sequence of actions
                            action_t = actions[t]  # (action_horizon, action_dim)
                        
                        # Store: obs, action, return
                        self.data.append({
                            'obs': obs_t,
                            'action': action_t,
                            'return': returns[t],
                            'file_idx': file_idx,
                            'demo_key': demo_key,
                            'timestep': t,
                        })
        
        # Split into train/val
        total_samples = len(self.data)
        split_idx = int(total_samples * self.SPLIT.train)
        
        if self.split == 'train':
            self.data = self.data[:split_idx]
        else:
            self.data = self.data[split_idx:]
        
        print(f"{self.split} dataset size: {len(self.data)}")

    def compute_normalization_stats(self, obs_keys_to_normalize):
        """
        Compute normalization statistics for observations and actions.
        """
        if len(obs_keys_to_normalize) == 0:
            return {}
        
        print("Computing normalization statistics...")
        
        stats = {}
        
        # Collect all data for statistics
        all_obs = {k: [] for k in obs_keys_to_normalize if k in self.obs_keys}
        all_actions = []
        
        for sample in tqdm(self.data, desc="Collecting stats"):
            obs = sample['obs']
            action = sample['action']
            
            for k in all_obs.keys():
                all_obs[k].append(obs[k])
            all_actions.append(action)
        
        # Compute stats for observations
        for k in all_obs.keys():
            obs_array = np.array(all_obs[k])
            if self.obs_keys_to_modality[k] == 'rgb':
                # For images: mean/std over (C, H, W)
                mean = obs_array.mean(axis=(0, 2, 3), keepdims=True)
                std = obs_array.std(axis=(0, 2, 3), keepdims=True)
                min_val = obs_array.min(axis=(0, 2, 3), keepdims=True)
                max_val = obs_array.max(axis=(0, 2, 3), keepdims=True)
            else:
                # For low-dim: mean/std over first dimension
                mean = obs_array.mean(axis=0, keepdims=True)
                std = obs_array.std(axis=0, keepdims=True)
                min_val = obs_array.min(axis=0, keepdims=True)
                max_val = obs_array.max(axis=0, keepdims=True)
            
            stats[k] = {
                'mean': mean.squeeze(),
                'std': std.squeeze(),
                'min': min_val.squeeze(),
                'max': max_val.squeeze(),
            }
        
        # Compute stats for actions
        actions_array = np.array(all_actions)
        if len(actions_array.shape) == 2:
            # (N, action_dim)
            mean = actions_array.mean(axis=0)
            std = actions_array.std(axis=0)
            min_val = actions_array.min(axis=0)
            max_val = actions_array.max(axis=0)
        else:
            # (N, action_horizon, action_dim)
            mean = actions_array.mean(axis=0)
            std = actions_array.std(axis=0)
            min_val = actions_array.min(axis=0)
            max_val = actions_array.max(axis=0)
        
        stats['actions'] = {
            'mean': mean,
            'std': std,
            'min': min_val,
            'max': max_val,
        }
        
        return stats

    def get_normalization_stats(self):
        """Return normalization statistics."""
        return self.normalization_stats

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Returns a single sample: (obs, action, return)
        """
        sample = self.data[idx]
        
        # Convert to tensors
        obs = {}
        for k, v in sample['obs'].items():
            if isinstance(v, np.ndarray):
                obs[k] = torch.from_numpy(v).float()
            else:
                obs[k] = torch.tensor(v).float()
        
        action = sample['action']
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action).float()
        else:
            action = torch.tensor(action).float()
        
        return_val = torch.tensor(sample['return']).float()
        
        return {
            'obs': obs,
            'actions': action,
            'returns': return_val,
        }

    def close_and_delete_hdf5_handle(self):
        """Close HDF5 file handles."""
        if self._hdf5_files is not None:
            for f in self._hdf5_files:
                try:
                    f.close()
                except:
                    pass
            self._hdf5_files = None

