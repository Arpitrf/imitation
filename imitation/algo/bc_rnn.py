import numpy as np
import torch.nn as nn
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

        self.nets["actor"] = nn.Sequential(
                            nn.LSTM(
                                input_size=policy_config.hidden_dim,
                                hidden_size=policy_config.hidden_dim,
                                num_layers=policy_config.num_layers,
                                batch_first=True
                            ),
                            MLP(
                                input_dim=policy_config.hidden_dim,
                                output_dim=self.action_dim,
                                hidden_units=[512, 512],
                                activation=nn.LeakyReLU(0.2)
                            )
                        )
        
    def forward(self, obs_dict):
        processed_obs = self.nets["obs_encoder"](obs_dict)
        actions = self.nets["actor"](processed_obs)
        return actions
                            

        
