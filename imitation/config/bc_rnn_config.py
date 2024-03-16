from imitation.utils.general_utils import AttrDict
from imitation.algo.bc_rnn import BC_RNN_GMM
from imitation.models.image_nets import ResNet18, SpatialSoftmax
from imitation.models.obs_nets import VisionCore, LowDimCore
from imitation.utils.dataset import SequenceDatasetMultiFile
import torch.nn as nn

train_config = AttrDict(
    output_dir="/home/shivin/Desktop/imitation/experiments/",
    batch_size=16,
    num_epochs=500,
    epoch_every_n_steps=500,
    log_every_n_epochs=1,
    save_every_n_epochs=25,
    seed=1
)

data_config = AttrDict(
    data=["/home/shivin/Desktop/imitation/data/color_lift_n100.h5"],
    dataset_class=SequenceDatasetMultiFile,
    dataset_kwargs=dict(
        seq_length=10,
        pad_seq_length=True,
        frame_stack=1,
        pad_frame_stack=True,
        dataset_keys=['actions'],
        hdf5_cache_mode='low_dim',
        hdf5_use_swmr=True
    ),
    num_workers=2
)

policy_config = AttrDict(
    policy_class=BC_RNN_GMM,
    horizon=10,
    hidden_dim=1000,
    num_layers=2,
    num_gaussians=5
)

observation_config = AttrDict(
    obs = AttrDict(
        low_dim = [
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos"
        ],
        rgb = [
            "agentview_image",
            "sideview_image"
        ],
        depth = [],
    ),
    obs_keys_to_normalize = [
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    ],
    encoder = AttrDict(
        low_dim = AttrDict(
            core_class=None,#LowDimCore,
            core_kwargs=dict(
                output_dim=16,
                hidden_units=[16],
                activation=nn.LeakyReLU(0.2),
                output_activation=nn.LeakyReLU(0.2),
            ),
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

config = AttrDict(
    train_config=train_config,
    data_config=data_config,
    observation_config=observation_config,
    policy_config=policy_config,
)