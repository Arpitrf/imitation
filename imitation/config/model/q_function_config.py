from imitation.utils.general_utils import AttrDict
from imitation.algo.q_function import QFunction
from imitation.models.image_nets import ResNet18, SpatialSoftmax
from imitation.models.obs_nets import VisionCore, LowDimCore
from imitation.data.q_dataset import QDataset
import torch.nn as nn
from collections import OrderedDict

action_horizon = 1  # Can be > 1 for action sequences

train_config = AttrDict(
    output_dir="/home/arpit/test_projects/bad2good/imitation/experiments/",
    batch_size=64,
    num_epochs=10000,
    epoch_every_n_steps=500,
    log_every_n_epochs=1,
    val_every_n_epochs=10,
    save_every_n_epochs=10,
    eval_every_n_epochs=25,
    seed=1,
    lr=3e-4,
    weight_decay=1e-4,
    scheduler='cosine',
    num_warmup_steps=1000,
)

data_config = AttrDict(
    data=[
        "/home/arpit/test_projects/bad2good/data/rollout_data/rollout_data.h5"
    ],
    dataset_class=QDataset,
    dataset_kwargs=dict(
        action_horizon=action_horizon,
        discount_factor=0.9,
        filter_successful_only=True,  # Only use episodes with terminal reward = 1.0
        terminal_reward_key='terminated',
        reward_key='reward',
    ),
    num_workers=4
)

policy_config = AttrDict(
    policy_class=QFunction,
    action_horizon=action_horizon,
    action_normalization_type='gaussian',  # 'gaussian' or 'bound'
    
    # Q-head architecture options: 'standard', 'dueling', 'residual'
    q_head_type='standard',  # Recommended: 'standard' for simplicity, 'dueling' for better performance
    
    # Q-head hyperparameters
    q_head_hidden=[256, 256, 256],  # Hidden layer dimensions
    q_head_activation=nn.ReLU(),  # Activation function
    q_head_normalization=nn.LayerNorm,  # Normalization (None, nn.LayerNorm, nn.BatchNorm1d)
)

observation_config = AttrDict(
    obs = OrderedDict(
        low_dim = [
            "right_eef_pos",
            "right_eef_ori",
            "right_gripper_states",
        ],
        rgb = [
            "external_sensor0_rgb"
        ],
        depth = [],
    ),
    obs_keys_to_normalize = {
        "right_eef_ori": 'gaussian',
        "right_gripper_states": 'gaussian',
    },
    encoder = AttrDict(
        low_dim = AttrDict(
            core_class=None,  # Identity for low-dim
            core_kwargs=dict(),
        ),
        rgb = AttrDict(
            core_class=VisionCore,
            core_kwargs=dict(
                backbone_class=ResNet18,
                backbone_kwargs=None,
                feature_dim=64,
                pool_class=SpatialSoftmax,
                pool_kwargs=dict(
                    num_kp=32,
                    learnable_temperature=False,
                    temperature=1.0,
                    noise_std=0.0,
                ),
            ),
        ),
        depth = AttrDict(
            core_class=None,
            core_kwargs=dict(),
        ),
    )
)

evaluator_config = None

config = AttrDict(
    train_config=train_config,
    data_config=data_config,
    observation_config=observation_config,
    policy_config=policy_config,
    evaluator_config=evaluator_config,
)

