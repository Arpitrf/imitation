import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imitation.utils.general_utils import AttrDict
from imitation.algo.base_algo import BaseAlgo
from imitation.utils.lr_scheduler import get_scheduler
from imitation.models.normalizers import DictNormalizer
from imitation.models.obs_nets import ObservationEncoder
from imitation.models.base_nets import MLP
from imitation.utils.tensor_utils import recursive_dict_list_tuple_apply
from imitation.utils.obs_utils import process_obs_dict
from imitation.utils.torch_utils import replace_bn_with_gn


class QFunction(BaseAlgo):
    """
    Q-Function for continuous action spaces.
    Uses observation encoder (vision + low-dim) and MLP Q-head.
    Supports action horizon > 1 by flattening action sequences.
    """

    def __init__(self, config):
        super(QFunction, self).__init__()
        
        self.config = config

        policy_config = config.policy_config
        observation_config = config.observation_config
        keys_to_shapes = config.keys_to_shapes
        
        action_dim = keys_to_shapes['ac_dim']
        self.action_horizon = policy_config.get('action_horizon', 1)
        
        self.nets = nn.ModuleDict()
        
        # Setup normalizers
        key_to_norm_type = observation_config.obs_keys_to_normalize.copy()
        key_to_norm_type['actions'] = policy_config.get('action_normalization_type', 'gaussian')
        normalizer = DictNormalizer(config.normalization_stats, key_to_norm_type=key_to_norm_type)
        self.nets["normalizer"] = normalizer

        # Observation encoder (same structure as FlowPolicy)
        obs_encoder = ObservationEncoder(
            observation_config, 
            keys_to_shapes['obs_shape'], 
            return_dict=False
        )
        obs_encoder = replace_bn_with_gn(obs_encoder)
        self.nets["obs_encoder"] = obs_encoder

        obs_feature_dim = obs_encoder.output_shape()
        
        # Q-head architecture options
        q_head_type = policy_config.get('q_head_type', 'standard')  # 'standard', 'dueling', 'residual'
        
        if q_head_type == 'standard':
            # Standard MLP: concat(obs_features, action) -> Q-value
            flat_action_dim = action_dim * self.action_horizon
            q_input_dim = obs_feature_dim + flat_action_dim
            
            q_head_hidden = policy_config.get('q_head_hidden', [256, 256, 256])
            q_head_activation = policy_config.get('q_head_activation', nn.ReLU())
            q_head_normalization = policy_config.get('q_head_normalization', nn.LayerNorm)
            
            self.nets["q_head"] = MLP(
                input_dim=q_input_dim,
                output_dim=1,
                hidden_units=q_head_hidden,
                normalization=q_head_normalization,
                activation=q_head_activation,
                output_activation=None
            )
            
        elif q_head_type == 'dueling':
            # Dueling architecture: V(s) + A(s, a)
            flat_action_dim = action_dim * self.action_horizon
            state_action_dim = obs_feature_dim + flat_action_dim
            
            hidden_units = policy_config.get('q_head_hidden', [256, 256])
            activation = policy_config.get('q_head_activation', nn.ReLU())
            normalization = policy_config.get('q_head_normalization', nn.LayerNorm)
            
            # Value stream: V(s)
            self.nets["value_head"] = MLP(
                input_dim=obs_feature_dim,
                output_dim=1,
                hidden_units=hidden_units,
                normalization=normalization,
                activation=activation,
                output_activation=None
            )
            
            # Advantage stream: A(s, a)
            self.nets["advantage_head"] = MLP(
                input_dim=state_action_dim,
                output_dim=1,
                hidden_units=hidden_units,
                normalization=normalization,
                activation=activation,
                output_activation=None
            )
            
        elif q_head_type == 'residual':
            # Residual connections for deeper networks
            flat_action_dim = action_dim * self.action_horizon
            q_input_dim = obs_feature_dim + flat_action_dim
            
            hidden_units = policy_config.get('q_head_hidden', [256, 256, 256, 256])
            activation = policy_config.get('q_head_activation', nn.ReLU())
            normalization = policy_config.get('q_head_normalization', nn.LayerNorm)
            
            # Build residual blocks
            layers = []
            input_dim = q_input_dim
            for hidden_dim in hidden_units:
                layers.append(nn.Linear(input_dim, hidden_dim))
                if normalization is not None:
                    layers.append(normalization(hidden_dim))
                layers.append(activation)
                input_dim = hidden_dim
            
            layers.append(nn.Linear(input_dim, 1))
            self.nets["q_head"] = nn.Sequential(*layers)
            
        else:
            raise ValueError(f"Unknown q_head_type: {q_head_type}")
        
        self.q_head_type = q_head_type
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim

    def get_optimizers_and_schedulers(self, **kwargs):
        assert 'num_epochs' in kwargs, 'num_epochs is required for QFunction optimizer initialization'
        assert 'epoch_every_n_steps' in kwargs, 'epoch_every_n_steps is required for QFunction optimizer initialization'

        optimizer = torch.optim.AdamW(
            self.parameters(), 
            lr=kwargs.get('lr', 3e-4), 
            betas=(0.9, 0.999), 
            eps=1e-8, 
            weight_decay=kwargs.get('weight_decay', 1e-4)
        )
        lr_scheduler = get_scheduler(
            name=kwargs.get('scheduler', 'cosine'),
            optimizer=optimizer,
            num_warmup_steps=kwargs.get('num_warmup_steps', 1000),
            num_training_steps=kwargs['num_epochs'] * kwargs['epoch_every_n_steps']
        )

        return [optimizer], [lr_scheduler]
        
    def forward(self, batch):
        """
        Forward pass: Q(s, a) -> scalar
        
        Args:
            batch: dict with keys 'obs' and 'actions'
                - 'obs': dict of observations (same format as FlowPolicy)
                - 'actions': tensor of shape (B, action_horizon, action_dim) or (B, action_dim)
        
        Returns:
            q_values: tensor of shape (B,)
        """
        obs = batch['obs']
        actions = batch['actions']
        
        # Normalize observations
        normalized_obs = self.nets["normalizer"].normalize(obs)
        
        # Encode observations
        obs_features = self.nets["obs_encoder"](normalized_obs)  # (B, obs_feature_dim)
        
        # Process actions
        if len(actions.shape) == 2:
            # (B, action_dim) -> add action_horizon dimension
            actions = actions.unsqueeze(1)  # (B, 1, action_dim)
        
        # Normalize actions
        B = actions.shape[0]
        actions_flat = actions.reshape(B, -1)  # (B, action_horizon * action_dim)
        actions_normalized = self.nets["normalizer"].normalize_by_key(actions_flat, 'actions')
        
        # Compute Q-values based on architecture
        if self.q_head_type == 'standard' or self.q_head_type == 'residual':
            # Concat obs and action
            q_input = torch.cat([obs_features, actions_normalized], dim=-1)  # (B, obs_feat + action_feat)
            q_values = self.nets["q_head"](q_input).squeeze(-1)  # (B,)
            
        elif self.q_head_type == 'dueling':
            # V(s) + A(s, a)
            value = self.nets["value_head"](obs_features)  # (B, 1)
            state_action = torch.cat([obs_features, actions_normalized], dim=-1)
            advantage = self.nets["advantage_head"](state_action)  # (B, 1)
            
            # Q(s, a) = V(s) + (A(s, a) - mean(A(s, a')))
            # For single action, this simplifies to V(s) + A(s, a)
            q_values = (value + advantage).squeeze(-1)  # (B,)
        
        return q_values
    
    def compute_loss(self, batch):
        """
        Compute MSE loss between predicted Q-values and Monte Carlo returns.
        
        Args:
            batch: dict with keys 'obs', 'actions', 'returns'
                - 'returns': tensor of shape (B,) with Monte Carlo returns
        
        Returns:
            losses: AttrDict with 'mse' and 'total' keys
        """
        q_values = self.forward(batch)  # (B,)
        returns = batch['returns']  # (B,)
        
        # Ensure returns are on the same device
        if isinstance(returns, np.ndarray):
            returns = torch.from_numpy(returns).float().to(self.device)
        else:
            returns = returns.float().to(self.device)
        
        losses = AttrDict()
        loss = F.mse_loss(q_values, returns, reduction='mean')
        
        losses.mse = loss
        losses.total = losses.mse
        
        return losses
    
    def post_step_update(self):
        pass

    def preprocess_obs(self, obs, batched=False):
        """Preprocess observations (same as FlowPolicy)."""
        obs = process_obs_dict(obs, self.config.keys_to_modality)

        if not batched:
            obs = recursive_dict_list_tuple_apply(
                obs,
                {
                    torch.Tensor: lambda x: x[None].float().to(self.device),
                    np.ndarray: lambda x: torch.from_numpy(x)[None].float().to(self.device),
                    type(None): lambda x: x,
                }
            )
        else:
            obs = recursive_dict_list_tuple_apply(
                obs,
                {
                    torch.Tensor: lambda x: x.float().to(self.device),
                    np.ndarray: lambda x: torch.from_numpy(x).float().to(self.device),
                    type(None): lambda x: x,
                }
            )

        return obs

    @torch.no_grad()
    def predict_q_value(self, obs, action, batched=False):
        """
        Predict Q-value for given observation and action.
        
        Args:
            obs: observation dict
            action: tensor of shape (action_horizon, action_dim) or (action_dim,)
            batched: whether obs/action are batched
        
        Returns:
            q_value: scalar or tensor of Q-values
        """
        self.eval()
        
        obs = self.preprocess_obs(obs, batched=batched)
        
        if not batched:
            if isinstance(action, np.ndarray):
                action = torch.from_numpy(action).float().to(self.device)
            if len(action.shape) == 1:
                action = action.unsqueeze(0)  # (1, action_dim)
            action = action.unsqueeze(0)  # (1, 1, action_dim) or (1, action_horizon, action_dim)
        else:
            if isinstance(action, np.ndarray):
                action = torch.from_numpy(action).float().to(self.device)
            if len(action.shape) == 2:
                action = action.unsqueeze(1)  # (B, 1, action_dim)
        
        batch = {'obs': obs, 'actions': action}
        q_value = self.forward(batch)
        
        self.train()
        return q_value.cpu().numpy() if not batched else q_value.cpu().numpy()

