import numpy as np
import torch
import torch.nn as nn

from imitation.algo.base_algo import BaseAlgo
from imitation.utils.general_utils import AttrDict
from imitation.models.normalizers import DictNormalizer
from imitation.models.obs_nets import ObservationEncoder
from imitation.models.base_nets import MLP
from imitation.models.distribution_nets import MDN
import torch.distributions as D

from imitation.utils.obs_utils import process_obs_dict
from imitation.utils.tensor_utils import recursive_dict_list_tuple_apply
from imitation.utils.file_utils import get_obs_key_to_modality_from_config

class BC_RNN_GMM(BaseAlgo):

    def __init__(self, config):
        super(BC_RNN_GMM, self).__init__()
        
        self.config = config

        policy_config = config.policy_config
        observation_config = config.observation_config
        keys_to_shapes = config.keys_to_shapes
        
        action_dim = keys_to_shapes['ac_dim']

        self.nets = nn.ModuleDict()
        normalizer = DictNormalizer(config.normalization_stats, type='gaussian')
        self.nets["normalizer"] = normalizer
        
        obs_encoder = ObservationEncoder(observation_config, keys_to_shapes['obs_shape'], return_dict=False)
        self.nets["obs_encoder"] = nn.Sequential(
                    obs_encoder,
                    MLP(
                        input_dim=obs_encoder.output_shape(),
                        output_dim=obs_encoder.output_shape(),
                        hidden_units=[obs_encoder.output_shape()],
                        activation=nn.LeakyReLU(0.2),
                        output_activation=nn.LeakyReLU(0.2)
                    )
                )

        self.nets["rnn"] = nn.LSTM(
                input_size=obs_encoder.output_shape(),
                hidden_size=policy_config.hidden_dim,
                num_layers=policy_config.num_layers,
                batch_first=True
            )
        
        self.nets["action_head"] = MDN(
                input_size=policy_config.hidden_dim,
                output_size=action_dim,
                num_gaussians=policy_config.num_gaussians,
                has_time_dimension=True
            )

        self._rnn_hidden_state = None
        self.horizon = policy_config.horizon
        self._rnn_counter = 0

    def get_optimizers_and_schedulers(self, **kwargs):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100000], gamma=0.1)

        return [optimizer], [lr_scheduler]
        
    def forward(self, batch, hidden_state=None, get_hidden_state=False):
        batch['obs'] = self.nets["normalizer"].normalize(batch['obs'])

        out = self.nets["obs_encoder"](batch['obs'])
        out, (h, c) = self.nets["rnn"](out, hidden_state)
        out = self.nets["action_head"](out)

        if get_hidden_state:
            return out, (h, c)
        return out
    
    def compute_loss(self, batch, action_dist: D.MixtureSameFamily):
        batch['actions'] = self.nets["normalizer"].normalize_by_key(batch['actions'], 'actions')

        losses = AttrDict()
        losses.nll = -action_dist.log_prob(batch['actions']).mean()
                            
        losses.total = losses.nll # move this step to super class
        return losses
    
    def get_rnn_init_state(self):
        h_0 = torch.zeros(self.config.policy_config.num_layers, self.config.policy_config.hidden_dim, device=self.device)
        c_0 = torch.zeros(self.config.policy_config.num_layers, self.config.policy_config.hidden_dim, device=self.device)

        return (h_0, c_0)
    
    @torch.no_grad()
    def get_action(self, obs):
        self.eval()
        
        # obs_keys_to_modality = get_obs_key_to_modality_from_config(self.config.observation_config) # 
        obs_keys_to_modality = self.config.keys_to_modality
        obs = process_obs_dict(obs, obs_keys_to_modality) # divides by 255 and changes hwc->chw
        
        obs = recursive_dict_list_tuple_apply(
                obs,
                {
                    torch.Tensor: lambda x: x[None].float().to(self.device),
                    np.ndarray: lambda x: torch.from_numpy(x)[None].float().to(self.device),
                    type(None): lambda x: x,
                }
            )
        
        if self._rnn_counter % self.horizon == 0:
            self._rnn_hidden_state = self.get_rnn_init_state()

        self._rnn_counter += 1
        action_dist, self._rnn_hidden_state = self.forward({'obs': obs}, hidden_state=self._rnn_hidden_state, get_hidden_state=True)
        action = action_dist.sample()

        action = self.nets["normalizer"].denormalize_by_key(action, 'actions') 

        self.train() 
        return action[0].cpu().numpy()
        
    def reset(self):
        self._rnn_hidden_state = None
        self._rnn_counter = 0