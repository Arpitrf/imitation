import numpy as np
import torch
import torch.nn as nn
from imitation.utils.general_utils import AttrDict
from imitation.models.obs_nets import ObservationEncoder
from imitation.models.base_nets import MLP

class BC_RNN_GMM(nn.Module):

    def __init__(self, policy_config, observation_config, keys_to_shapes):
        super(BC_RNN_GMM, self).__init__()

        self.policy_config = policy_config
        self.action_dim = keys_to_shapes['ac_dim']
        self.horizon = policy_config.horizon

        self.nets = nn.ModuleDict()

        obs_encoder = ObservationEncoder(observation_config, keys_to_shapes['obs_shape'], return_dict=False)
        self.nets["obs_encoder"] = nn.Sequential(
            obs_encoder,
            MLP(
                    input_dim=np.prod(obs_encoder.output_shape()),
                    output_dim=policy_config.hidden_dim,
                    hidden_units=[512, 512],
                    activation=nn.LeakyReLU(0.2)
            )
        )

        self.nets["rnn"] = nn.LSTM(
                input_size=policy_config.hidden_dim,
                hidden_size=policy_config.hidden_dim,
                num_layers=policy_config.num_layers,
                batch_first=True
            )
        
        self.nets["action_head"] = MLP(
                input_dim=policy_config.hidden_dim,
                output_dim=self.action_dim,
                hidden_units=[policy_config.hidden_dim, policy_config.hidden_dim],
                activation=nn.LeakyReLU(0.2)
            )

    def get_optimizers_and_schedulers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100000], gamma=0.1)

        return [optimizer], [lr_scheduler]
        
    def forward(self, batch):
        out = self.nets["obs_encoder"](batch['obs'])
        out = self.nets["rnn"](out)[0]
        actions = self.nets["action_head"](out)
        return actions
    
    def compute_loss(self, batch, actions):
        losses = AttrDict()
        losses.mse = torch.nn.functional.mse_loss(actions, batch['actions'])
                            
        losses.total = losses.mse # move this step to super class
        return losses
        
