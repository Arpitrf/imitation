from imitation.utils.general_utils import AttrDict
from imitation.algo.diffusion_policy import DiffusionPolicy
from imitation.models.image_nets import ResNet18, SpatialSoftmax
from imitation.models.obs_nets import VisionCore, LowDimCore
from imitation.utils.dataset import SequenceDatasetMultiFile
import torch.nn as nn
import diffusers
from collections import OrderedDict

seq_length = 8

train_config = AttrDict(
    output_dir="/home/shivin/imitation/experiments/",
    batch_size=32,
    num_epochs=1000,
    epoch_every_n_steps=500,
    log_every_n_epochs=1,
    val_every_n_epochs=5,
    save_every_n_epochs=25,
    eval_every_n_epochs=25,
    seed=1
)

data_config = AttrDict(
    data=["/home/shivin/imitation/data/multi_stage_n300.h5"],
    dataset_class=SequenceDatasetMultiFile,
    dataset_kwargs=dict(
        seq_length=seq_length,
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
    policy_class=DiffusionPolicy,
    horizon=seq_length,
    n_obs_steps=2,
    diffusion_step_embed_dim=128,
    down_dims=[256,512,1024],
    kernel_size=5,
    n_groups=8,
    cond_predict_scale=True,
    n_action_steps=seq_length,
    input_pertub=0.1,

    use_ema=False,
    ema_power=0.75,

    noise_schedular_class=diffusers.DDIMScheduler,
    noise_schedular_kwargs=dict(
        num_train_timesteps=50,
        beta_start=1e-4,
        beta_end=2e-2,
        beta_schedule="squaredcos_cap_v2",
        clip_sample=True,
        set_alpha_to_one=True,
        steps_offset=0,
        prediction_type='epsilon'
    ),
    # noise_schedular_class=diffusers.schedulers.scheduling_ddpm.DDPMScheduler,
    # noise_schedular_kwargs=dict(
    #     num_train_timesteps=100,
    #     beta_start=1e-4,
    #     beta_end=2e-2,
    #     beta_schedule="squaredcos_cap_v2",
    #     clip_sample=True,
    #     variance_type='fixed_small',
    #     prediction_type='epsilon'
    # ),
    action_normalization_type=None, #'gaussian', 'bounds'
)

observation_config = AttrDict(
    obs = OrderedDict(
        low_dim = [
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
        ],
        rgb = [
            "agentview_image",
            "robot0_eye_in_hand_image",
        ],
        depth = [],
    ),
    obs_keys_to_normalize = {
        "robot0_eef_pos": 'gaussian',
        "robot0_eef_quat": 'gaussian',
        "robot0_gripper_qpos": 'gaussian',
    },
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

from l2l.config.env.robosuite.multi_stage import env_config
from imitation.evaluators.robosuite_evaluator import RobosuiteEvaluator
evaluator_config = AttrDict(
    evaluator=RobosuiteEvaluator,
    env_config = env_config,
    n_rollouts = 10,
    max_steps = 100,
)

config = AttrDict(
    train_config=train_config,
    data_config=data_config,
    observation_config=observation_config,
    policy_config=policy_config,
    evaluator_config=evaluator_config,
)