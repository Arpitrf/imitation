import numpy as np
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from imitation.utils.general_utils import AttrDict
from imitation.algo.base_algo import BaseAlgo
from imitation.utils.lr_scheduler import get_scheduler
from imitation.models.normalizers import DictNormalizer
from imitation.models.obs_nets import ObservationEncoder
from imitation.models.conditional_unet import ConditionalUnet1D
from imitation.models.base_nets import MLP
from imitation.utils.tensor_utils import recursive_dict_list_tuple_apply
from einops import reduce

from imitation.utils.obs_utils import process_obs_dict
from imitation.utils.torch_utils import replace_bn_with_gn

from collections import deque

class CompiMLPModel(nn.Module):
    def __init__(self, action_dim, global_cond_dim):
        super(CompiMLPModel, self).__init__()
        self.net = MLP(
            input_dim= action_dim*2 + global_cond_dim,
            output_dim=1,
            hidden_units=[512, 512, 512],
            normalization=None,
            activation=nn.ReLU(),
            output_activation=None
        )

    def forward(self, model_inp):
        return self.net(model_inp)


class Compi(BaseAlgo):

    def __init__(self, config):
        super(Compi, self).__init__()
        
        self.config = config

        policy_config = config.policy_config
        observation_config = config.observation_config
        keys_to_shapes = config.keys_to_shapes
        
        action_dim = keys_to_shapes['ac_dim']
        
        self.nets = nn.ModuleDict()
        key_to_norm_type = observation_config.obs_keys_to_normalize
        key_to_norm_type['actions'] = config.policy_config.action_normalization_type
        normalizer = DictNormalizer(config.normalization_stats, key_to_norm_type=key_to_norm_type)
        self.nets["normalizer"] = normalizer

        obs_encoder = ObservationEncoder(observation_config, keys_to_shapes['obs_shape'], return_dict=False)
        obs_encoder = replace_bn_with_gn(obs_encoder)
        self.nets["obs_encoder"] = obs_encoder

        obs_feature_dim = obs_encoder.output_shape()
        global_cond_dim = obs_feature_dim * policy_config.n_obs_steps

        # model = CompiMLPModel(
        #     input_dim=action_dim*2 + global_cond_dim,
        #     output_dim=1,
        # )
        model = MLP(
            input_dim= action_dim*policy_config.n_action_steps*2 + global_cond_dim,
            output_dim=1,
            hidden_units=[512, 512, 512],
            normalization=None,
            activation=nn.ReLU(),
            output_activation=None
        )
        
        self.nets["model"] = model

        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = policy_config.n_action_steps
        self.n_obs_steps = policy_config.n_obs_steps

        self.training_steps = 0
        self.n_steps = 10
        self.double_every = 2500
        self.max_steps = 1000
        self.num_inference_steps = policy_config.num_inference_steps

        policy_config.noise_schedular_kwargs['num_train_timesteps'] = self.n_steps
        self.noise_scheduler = policy_config.noise_schedular_class(**policy_config.noise_schedular_kwargs)
        self.reset()

    def get_optimizers_and_schedulers(self, **kwargs):
        assert 'num_epochs' in kwargs, 'num_epochs is required for DiffusionPolicy optimizer initialization'
        assert 'epoch_every_n_steps' in kwargs, 'epoch_every_n_steps is required for DiffusionPolicy optimizer initialization'

        optimizer = torch.optim.AdamW(self.parameters(), lr=3e-4, betas=(0.95, 0.999), eps=1e-8, weight_decay=1e-4)
        lr_scheduler = get_scheduler(
            name='cosine',
            optimizer=optimizer,
            num_warmup_steps=1000,
            num_training_steps=kwargs['num_epochs'] * kwargs['epoch_every_n_steps']
        )

        return [optimizer], [lr_scheduler]
        
    def forward(self, batch):
        return None
    
    def compute_loss(self, batch):
        actions = batch['actions'][:, -1]
        actions = self.nets["normalizer"].normalize_by_key(actions, 'actions')
        B, T, _ = actions.shape
        actions = actions.view(B, -1)

        # obs as global cond
        required_obs = recursive_dict_list_tuple_apply(batch['obs'], {torch.Tensor: lambda x: x[:, :self.n_obs_steps, ...].clone()})
        normalized_obs = self.nets["normalizer"].normalize(required_obs)

        obs_features = self.nets["obs_encoder"](normalized_obs)
        global_cond = obs_features.reshape(B, -1)

        noise = torch.randn(actions.shape, device=actions.device)

        timesteps1 = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps-1, 
            (B,), device=actions.device
        ).long()
        timesteps2 = timesteps1+1

        noisy_actions1 = self.noise_scheduler.add_noise(actions, noise, timesteps1)
        noisy_actions2 = self.noise_scheduler.add_noise(actions, noise, timesteps2)

        small_added_noise = actions + 0.1*(2*torch.rand(actions.shape, device=actions.device)-1)

        inp1 = torch.cat([global_cond, noisy_actions1, noisy_actions2], dim=1)
        inp2 = torch.cat([global_cond, noisy_actions2, noisy_actions1], dim=1)
        # model_inp = torch.cat([inp1, inp2], dim=0)
        inp3 = torch.cat([global_cond, actions, small_added_noise], dim=1)
        inp4 = torch.cat([global_cond, small_added_noise, actions], dim=1)
        model_inp = torch.cat([inp1, inp2, inp3, inp4], dim=0)

        l1 = torch.zeros((B, 1), device=actions.device)
        l2 = torch.ones((B, 1), device=actions.device)
        # labels = torch.cat([l1, l2], dim=0)
        l3 = torch.zeros((B, 1), device=actions.device)
        l4 = torch.ones((B, 1), device=actions.device)
        labels = torch.cat([l1, l2, l3, l4], dim=0)

        pred = self.nets["model"](model_inp)

        losses = AttrDict()
        loss = F.binary_cross_entropy_with_logits(pred, labels.float(), reduction='none')

        if (self.training_steps+1) % self.double_every == 0:
            self.n_steps = min(self.n_steps * 2, self.max_steps)
            print(f"Training steps: {self.training_steps}, n_steps: {self.n_steps}")
        
        self.config.policy_config.noise_schedular_kwargs['num_train_timesteps'] = self.n_steps        
        self.noise_scheduler = self.config.policy_config.noise_schedular_class(
            **self.config.policy_config.noise_schedular_kwargs)
        self.training_steps += 1
        
        losses.ce = loss.mean()
        losses.total = losses.ce
        return losses
    
    def post_step_update(self):
        pass

    def preprocess_obs(self, obs, batched=False):
        obs = process_obs_dict(obs, self.config.keys_to_modality) # divides by 255 and changes hwc->chw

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
    
    def get_action(self, obs, batched=False):
        model = self.nets

        self.eval()
        obs = self.preprocess_obs(obs, batched=batched)
        obs = self.nets["normalizer"].normalize(obs)
        with torch.no_grad():
            obs_features = model["obs_encoder"](obs)

        self.obs_queue.append(obs_features.detach())
        while len(self.obs_queue) < self.n_obs_steps:
            self.obs_queue.append(obs_features.clone())
        
        if len(self.action_queue) > 0:
            action = self.action_queue.popleft()
            self.train()
            return action

        global_cond = torch.cat(list(self.obs_queue), dim=1).detach()
        pred_action = torch.randn((global_cond.shape[0], self.action_dim*self.n_action_steps), device=global_cond.device, requires_grad=True)

        n_epochs = self.num_inference_steps
        optimizer = torch.optim.Adam([pred_action], lr=0.1)
        schedular = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)
        for i in range(n_epochs):
            y1 = pred_action.clone().detach()
            
            pred = model["model"](torch.cat([global_cond, y1, pred_action], dim=-1))
            loss = F.binary_cross_entropy_with_logits(pred, torch.ones_like(pred), reduction='none').mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedular.step()
        
        # unnormalize actions
        pred_action = pred_action.view(pred_action.shape[0], self.n_action_steps, self.action_dim)
        pred_action = self.nets["normalizer"].unnormalize_by_key(pred_action, 'actions')
        pred_action = pred_action.permute(1, 0, 2)
        self.action_queue.extend(pred_action.detach().cpu().numpy())

        action = self.action_queue.popleft()
        self.train()
        return action

    def to(self, device):
        super().to(device)

    def reset(self):
        self.obs_queue = deque(maxlen=self.n_obs_steps)
        self.action_queue = deque(maxlen=self.n_action_steps)

    def get_output(self, obs):
        model = self.nets

        obs = self.preprocess_obs(obs, batched=True)
        obs = self.nets["normalizer"].normalize(obs)
        obs_features = model["obs_encoder"](obs)

        global_cond = obs_features.reshape(obs_features.shape[0], -1)
        
        pred_action = torch.randn((global_cond.shape[0], self.action_dim*self.n_action_steps), device=global_cond.device, requires_grad=True)

        n_epochs = self.num_inference_steps
        optimizer = torch.optim.Adam([pred_action], lr=0.1)
        schedular = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-5)
        for i in range(n_epochs):
            y1 = pred_action.clone().detach()
            
            pred = model["model"](torch.cat([global_cond, y1, pred_action], dim=1))
            loss = F.binary_cross_entropy_with_logits(pred, torch.ones_like(pred), reduction='none').mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedular.step()
        
        # unnormalize actions
        pred_action = self.nets["normalizer"].unnormalize_by_key(pred_action, 'actions')
        pred_action = pred_action.view(pred_action.shape[0], self.n_action_steps, self.action_dim)

        return pred_action.detach().cpu().numpy()
    
    def compute_directional_grad(self, obs, actions):
        model = self.nets

        # expected to already be normalized
        obs = self.preprocess_obs(obs, batched=True)
        obs_features = model["obs_encoder"](obs)
        obs_features.requires_grad = False
        
        B, T, _ = actions.shape
        actions = actions.view(actions.shape[0], -1)
        a1 = actions.clone()
        a2 = actions.clone()
        a1.requires_grad = False
        a2.requires_grad = True

        pred = model["model"](torch.cat([obs_features, a1, a2], dim=1))

        loss = F.binary_cross_entropy_with_logits(pred, torch.ones_like(pred), reduction='none').mean()
        loss.backward()
        grads = a2.grad.cpu().numpy().reshape(B, T, -1)
        
        return grads