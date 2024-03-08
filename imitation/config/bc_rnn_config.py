from imitation.utils.general_utils import AttrDict
from imitation.algo.bc_rnn import BC_RNN_GMM
from imitation.models.image_nets import ResNet18
from imitation.models.obs_nets import VisionCore, LowDimCore
import torch.nn as nn

train = AttrDict(
    data=["/home/shivin/Desktop/imitation/data/color_lift_n100.h5"],
    output_dir="",
    batch_size=32,
    num_epochs=100,
    seq_length=10,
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
                pool_class=None,
                pool_kwargs=None,
                flatten=True,
                feature_dim=256
            ),
        ),
        depth = AttrDict(
            core_class=None,
            core_kwargs=dict(),
        ),
    )
)


policy_config = AttrDict(
    policy_class=BC_RNN_GMM,
    horizon=10,
    hidden_dim=1000,
    num_layers=2,
)

config = AttrDict(
    train_config=train,
    observation_config=observation_config,
    policy_config=policy_config,
)