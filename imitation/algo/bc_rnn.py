import numpy as np
import torch
import torch.nn as nn

from imitation.algo.base_algo import BaseAlgo
from imitation.utils.general_utils import AttrDict
from imitation.models.obs_nets import ObservationEncoder
from imitation.models.base_nets import MLP
from imitation.models.distribution_nets import MDN
import torch.distributions as D

class BC_RNN_GMM(BaseAlgo):

    def __init__(self, config):
        super(BC_RNN_GMM, self).__init__()
        
        self.config = config

        policy_config = config.policy_config
        observation_config = config.observation_config
        keys_to_shapes = config.keys_to_shapes

        action_dim = keys_to_shapes['ac_dim']
        self.horizon = policy_config.horizon

        self.nets = nn.ModuleDict()

        obs_encoder = ObservationEncoder(observation_config, keys_to_shapes['obs_shape'], return_dict=False)
        self.nets["obs_encoder"] = obs_encoder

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

    def get_optimizers_and_schedulers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100000], gamma=0.1)

        return [optimizer], [lr_scheduler]
        
    def forward(self, batch):
        out = self.nets["obs_encoder"](batch['obs'])
        out, (h, c) = self.nets["rnn"](out)
        out = self.nets["action_head"](out)
        return out
    
    def compute_loss(self, batch, action_dist: D.MixtureSameFamily):
        losses = AttrDict()
        losses.nll = -action_dist.log_prob(batch['actions']).mean()
                            
        losses.total = losses.nll # move this step to super class
        return losses