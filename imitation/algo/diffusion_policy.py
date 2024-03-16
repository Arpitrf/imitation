import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from imitation.utils.general_utils import AttrDict
from imitation.algo.base_algo import BaseAlgo
from imitation.utils.lr_scheduler import get_scheduler
from imitation.models.obs_nets import ObservationEncoder
from imitation.models.base_nets import MLP
from imitation.models.conditional_unet import ConditionalUnet1D
from imitation.models.mask_generator import LowdimMaskGenerator
from imitation.utils.tensor_utils import recursive_dict_list_tuple_apply
from einops import reduce

class DiffusionPolicy(BaseAlgo):

    def __init__(self, config):
        super(DiffusionPolicy, self).__init__()
        
        self.config = config

        policy_config = config.policy_config
        observation_config = config.observation_config
        keys_to_shapes = config.keys_to_shapes
        
        action_dim = keys_to_shapes['ac_dim']
        
        self.nets = nn.ModuleDict()

        obs_encoder = ObservationEncoder(observation_config, keys_to_shapes['obs_shape'], return_dict=False)
        self.nets["obs_encoder"] = obs_encoder

        obs_feature_dim = obs_encoder.output_shape()

        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if policy_config.obs_as_global_cond:
            input_dim = action_dim
            global_cond_dim = obs_feature_dim * policy_config.n_obs_steps

        model = ConditionalUnet1D(
            input_dim=input_dim,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=policy_config.diffusion_step_embed_dim,
            down_dims=policy_config.down_dims,
            kernel_size=policy_config.kernel_size,
            n_groups=policy_config.n_groups,
            cond_predict_scale=policy_config.cond_predict_scale
        )

        self.nets["model"] = model

        self.noise_scheduler = policy_config.noise_schedular_class(
            **policy_config.noise_schedular_kwargs
        )

        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if policy_config.obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=policy_config.n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )

        self.horizon = policy_config.horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = policy_config.n_action_steps
        self.n_obs_steps = policy_config.n_obs_steps
        self.obs_as_global_cond = policy_config.obs_as_global_cond
        self.input_pertub = policy_config.input_pertub

        # if num_inference_steps is None:
        num_inference_steps = self.noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

    def get_optimizers_and_schedulers(self, **kwargs):
        assert 'num_epochs' in kwargs, 'num_epochs is required for DiffusionPolicy optimizer initialization'
        assert 'epoch_every_n_steps' in kwargs, 'epoch_every_n_steps is required for DiffusionPolicy optimizer initialization'

        optimizer = torch.optim.AdamW(self.parameters(), lr=3e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-4)
        lr_scheduler = get_scheduler(
            name='cosine',
            optimizer=optimizer,
            num_warmup_steps=500,
            num_training_steps=kwargs['num_epochs'] * kwargs['epoch_every_n_steps']
        )

        return [optimizer], [lr_scheduler]
        
    def forward(self, batch):
        return None
    
    def compute_loss(self, batch, forward_out):
        actions = batch['actions']
        B, T = actions.shape[:2]

        global_cond = None
        if self.obs_as_global_cond:
            required_obs = recursive_dict_list_tuple_apply(batch['obs'], {torch.Tensor: lambda x: x[:, :self.n_obs_steps, ...]})
            obs_features = self.nets["obs_encoder"](required_obs)
            global_cond = obs_features.reshape(B, -1)

        # condition_mask = self.mask_generator(actions.shape)

        noise = torch.randn(actions.shape, device=actions.device)
        noise_new = noise + self.input_pertub * torch.randn(actions.shape, device=actions.device)

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, 
            (B,), device=actions.device
        ).long()

        noisy_actions = self.noise_scheduler.add_noise(
            actions, noise_new, timesteps
        )

        # loss_mask = ~condition_mask
        # noisy_actions[condition_mask] = cond_data[condition_mask]

        pred = self.nets["model"](
            noisy_actions, timesteps, global_cond=global_cond
        )

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = actions
        else:
            raise NotImplementedError

        losses = AttrDict()
        loss = F.mse_loss(pred, target, reduction='none')
        # loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        losses.mse = loss.mean()
        losses.total = losses.mse
        return losses


if __name__=='__main__':
    from imitation.utils.general_utils import AttrDict
    from imitation.config.diffusion_policy_config import config
    from imitation.utils.file_utils import get_all_obs_keys_from_config, get_shape_metadata_from_dataset, get_obs_key_to_modality_from_config

    obs_keys = get_all_obs_keys_from_config(config.observation_config)
    obs_key_to_modality = get_obs_key_to_modality_from_config(config.observation_config)
    shape_meta = get_shape_metadata_from_dataset(config.data_config.data[0], all_obs_keys=obs_keys, obs_key_to_modality=obs_key_to_modality)
    
    model_config = AttrDict(
        policy_config=config.policy_config,
        observation_config=config.observation_config,
        keys_to_shapes=shape_meta
    )
    model = DiffusionPolicy(model_config)
    
    print(model)
