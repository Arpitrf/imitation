import os
import cv2
import time
import h5py
import yaml
from collections import defaultdict
import numpy as np
np.set_printoptions(precision=3, suppress=True)
import torch as th
from scipy.spatial.transform import Rotation as R

from imitation.algo.bc_ce import BC_CrossEntropy
from imitation.algo.bc_rnn import BC_RNN
from imitation.algo.flow_policy import FlowPolicy
from imitation.utils.obs_utils import process_obs_dict
from imitation.utils.vis_utils import get_saliency_maps, write_video

import omnigibson as og
from omnigibson.macros import gm

gm.USE_GPU_DYNAMICS = True

def update_env_retval(env, reward, terminated):
    obj = env.scene.object_registry("name", "pedestal_table_1")
    contacts = obj.contact_list()
    contact_bodies = [(contact.body0, contact.body1) for contact in contacts]
    # print(f"Contact bodies: {contact_bodies}")
    for body_name in contact_bodies:
        if "robot" in body_name[0] or "robot" in body_name[1]:
            terminated = True
            reward = 1.0
            break
    return reward, terminated

def flush_current_file(hdf5_file):
    hdf5_file.flush()  # Flush data to disk to avoid large memory footprint
    # Retrieve the file descriptor and use os.fsync() to flush to disk
    fd = hdf5_file.id.get_vfd_handle()
    os.fsync(fd)

def process_traj_to_hdf5(traj_data, traj_grp_name, nested_keys=("obs",), data_grp=None, hdf5_file=None, compression=None):
        """
        Processes trajectory data @traj_data and stores them as a new group under @traj_grp_name.
        Similar to DataWrapper.process_traj_to_hdf5 but adapted for standalone use.

        Args:
            traj_data (list of dict): Trajectory data, where each entry is a keyword-mapped set of data for a single
                sim step
            traj_grp_name (str): Name of the trajectory group to store
            nested_keys (list of str): Name of key(s) corresponding to nested data in @traj_data. This specific data
                is assumed to be its own keyword-mapped dictionary of numpy array values, and will be parsed
                differently from the rest of the data
            data_grp (None or h5py.Group): If specified, the h5py Group under which a new group with name
                @traj_grp_name will be created. If None, will default to "data" group
            hdf5_file (h5py.File): HDF5 file object (required if data_grp is None)
            compression (dict): Compression arguments for HDF5 datasets

        Returns:
            h5py.Group: Generated hdf5 group storing the recorded trajectory data
        """
        if compression is None:
            compression = {}
        
        nested_keys = set(nested_keys)
        if data_grp is None:
            if hdf5_file is None:
                raise ValueError("Either data_grp or hdf5_file must be provided")
            data_grp = hdf5_file.require_group("data")
        
        traj_grp = data_grp.create_group(traj_grp_name)
        traj_grp.attrs["num_samples"] = len(traj_data)

        # Create the data dictionary -- this will dynamically add keys as we iterate through our trajectory
        # We need to do this because we're not guaranteed to have a full set of keys at every trajectory step; e.g.
        # if the first step only has state or observations but no actions
        data = defaultdict(list)
        for key in nested_keys:
            data[key] = defaultdict(list)

        for step_data in traj_data:
            for k, v in step_data.items():
                if k in nested_keys:
                    for mod, step_mod_data in v.items():
                        # Convert to numpy if tensor
                        if isinstance(step_mod_data, th.Tensor):
                            step_mod_data = step_mod_data.cpu().numpy()
                        data[k][mod].append(step_mod_data)
                else:
                    # Convert to numpy if tensor
                    if isinstance(v, th.Tensor):
                        v = v.cpu().numpy()
                    data[k].append(v)

        for k, dat in data.items():
            # print(f"Key: {k}")
            # Skip over all entries that have no data
            if not dat:
                continue

            # Create datasets for all keys with valid data
            if k in nested_keys:
                obs_grp = traj_grp.create_group(k)
                for mod, traj_mod_data in dat.items():
                    # print(f"Mod: {mod}")
                    # Stack the list of arrays into a single array
                    traj_array = np.array(traj_mod_data)
                    obs_grp.create_dataset(mod, data=traj_array, **compression)
            else:
                # Stack the list of arrays into a single array
                traj_array = np.array(dat)
                traj_grp.create_dataset(k, data=traj_array, **compression)

        return traj_grp
 
def reset():
    env.reset()
    robot.set_joint_positions(robot._default_joint_pos)
    for _ in range(10): og.sim.step()
    
    robot_pos, robot_orn = robot.get_position_orientation()
    # Add some orientation noise
    delta_yaw = np.random.uniform(0.0, 0.3)
    # delta_yaw = 0.2
    dq = R.from_euler("z", delta_yaw)
    new_robot_orn = (dq * R.from_quat(robot_orn)).as_quat()
    robot.set_position_orientation(position=th.tensor([-1.5, 0.0, 0.0]), orientation=new_robot_orn)

    # robot.set_position_orientation(position=th.tensor([-1.5, 0.0, 0.0]))

    for _ in range(15): og.sim.step()
    obs, info = env.get_obs()
    return obs, info

def process_obs(obs, robot, batch_size=1):
    """
    Modifies @obs inplace for any relevant post-processing

    Args:
        obs (dict): Keyword-mapped relevant observations from the immediate env step
        info (dict): Keyword-mapped relevant information from the immediate env step
    """
    new_obs = dict()
    # if batch_size > 1:
    new_obs["external_sensor0_rgb"] = th.stack([obs["external"]["external_sensor0"]["rgb"] for _ in range(batch_size)])
    new_obs["right_eef_pos"] = th.stack([robot.get_eef_position("right") for _ in range(batch_size)])
    new_obs["right_eef_ori"] = th.stack([robot.get_eef_orientation("right") for _ in range(batch_size)])
    new_obs["right_ee_states"] = th.stack([th.cat([robot.get_eef_position("right"), robot.get_eef_orientation("right")]) for _ in range(batch_size)])
    new_obs["right_gripper_states"] = th.stack([robot.get_joint_positions()[robot.gripper_control_idx["right"]] for _ in range(batch_size)])
    new_obs["right_arm_joint_pos"] = th.stack([robot.get_joint_positions()[robot.arm_control_idx["right"]] for _ in range(batch_size)])
    # else:
    #     new_obs["external_sensor0_rgb"] = obs["external"]["external_sensor0"]["rgb"]
    #     new_obs["right_eef_pos"] = robot.get_eef_position("right")
    #     new_obs["right_eef_ori"] = robot.get_eef_orientation("right")
    #     new_obs["right_ee_states"] = th.cat([robot.get_eef_position("right"), robot.get_eef_orientation("right")])
    #     new_obs["right_gripper_states"] = robot.get_joint_positions()[robot.gripper_control_idx["right"]]
    #     new_obs["right_arm_joint_pos"] = robot.get_joint_positions()[robot.arm_control_idx["right"]]
    return new_obs


TASK_OBJECTS = {
    "pedestal_table_1": {
        "type": "DatasetObject",
        "name": "pedestal_table_1",
        "category": "pedestal_table",
        "model": "djflkd",
        "position": [-0.5, 0.0, 0.10],
        "orientation": [0.0, 0.0, 0.0, 1.0],
        "scale": [0.5, 0.5, 1.0],
        "visual_only": False,
    },
    "pedestal_table_2": {
        "type": "DatasetObject",
        "name": "pedestal_table_2",
        "category": "pedestal_table",
        "model": "djflkd",
        "position": [0.5, 1.0, 0.10],
        "orientation": [0.0, 0.0, 0.0, 1.0],
        "scale": [0.5, 0.5, 1.0],
        "visual_only": False,
    }
}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default=None)
    args = parser.parse_args()

    rollout_hdf5_path = "/home/arpit/test_projects/bad2good/data/rollout_data/"
    os.makedirs(rollout_hdf5_path, exist_ok=True)

    # Load the module
    model = FlowPolicy.load_weights(args.ckpt)
    
    # Load the pre-selected configuration
    config_filename = os.path.join(og.example_config_path, "tiago_primitives.yaml")
    cfg = yaml.load(open(config_filename, "r"), Loader=yaml.FullLoader)

    # Overwrite any configs here
    cfg["scene"]["load_object_categories"] = ["floors", "walls", "breakfast_table"]

    # Always spawn robot at the origin with no rotation
    cfg["robots"][0]["position"] = [0.0, 0.0, 0.0]
    cfg["robots"][0]["orientation"] = [0.0, 0.0, 0.0, 1.0]
    cfg["robots"][0]["default_reset_mode"] = "tuck"
    cfg["robots"][0]["grasping_mode"] = "assisted"
    cfg["robots"][0]["obs_modalities"] = ["rgb", "depth"]
    cfg["robots"][0]["action_normalize"] = False
    cfg["robots"][0]["controller_config"] = {
        "arm_left": {
            "name": "InverseKinematicsController",
            "command_input_limits": None,
        },
        "gripper_left": {
            "name": "MultiFingerGripperController",
            "command_input_limits": (0.0, 1.0),
            "mode": "smooth",
        },
        "arm_right": {
            "name": "InverseKinematicsController",
            "command_input_limits": None,
        },
        "gripper_right": {
            "name": "MultiFingerGripperController",
            "command_input_limits": (0.0, 1.0),
            "mode": "smooth",
        },
    }

    # Add objects here
    cfg["objects"] = [TASK_OBJECTS[obj] for obj in TASK_OBJECTS]

    # Add sensors here
    EXTERNAL_CAMERA_CONFIGS = {
        "external_sensor_0": {
            "position": [-0.0384,  0.6999,  4.2217],
            "orientation": [-3.1065e-02,  9.6159e-06, -3.6627e-05,  9.9952e-01],
            "horizontal_aperture": 20.0,
            "relative_prim_path": f"/external_camera0",
        }
    }
    external_sensors_config = []
    for name, camera_cfg in EXTERNAL_CAMERA_CONFIGS.items():
        i = name.split("_")[-1]
        position = camera_cfg["position"]
        orientation = camera_cfg["orientation"]
        external_sensors_config.append({
            "sensor_type": "VisionSensor",
            "name": f"external_sensor{i}",
            "relative_prim_path": camera_cfg["relative_prim_path"],
            "modalities": ["rgb", "depth"],
            "sensor_kwargs": {
                "image_height": 256,
                "image_width": 256,
                "horizontal_aperture": camera_cfg["horizontal_aperture"],
            },
            "position": th.tensor(position, dtype=th.float32),
            "orientation": th.tensor(orientation, dtype=th.float32),
            "pose_frame": "world",
        })
    cfg["env"]["external_sensors"] = external_sensors_config

    # Load the environment
    env = og.Environment(configs=cfg)
    robot = env.robots[0]
    robot.set_joint_positions(robot._default_joint_pos)
    robot.set_position_orientation(position=th.tensor([-1.5, 0.0, 0.0]))

    for _ in range(10): 
        og.sim.step()

    # Modify any objects here
    env.scene.object_registry("name", "ceilings_phrrml_0").visible = False

    # set viewer camera
    og.sim.viewer_camera.set_position_orientation(
        position=th.tensor([-0.0384,  0.6999,  4.2217]), 
        orientation=th.tensor([-3.1065e-02,  9.6159e-06, -3.6627e-05,  9.9952e-01])
    )

    for _ in range(100): 
        og.sim.step()

    # Get initial observation
    # obs, info = env.get_obs()
    obs, info = reset()

    # Get action space info
    # OmniGibson uses action_space from gym
    if hasattr(env, 'action_space'):
        action_space = env.action_space
        if hasattr(action_space, 'low') and hasattr(action_space, 'high'):
            low, high = action_space.low, action_space.high
        else:
            low, high = None, None
    else:
        low, high = None, None


    # Initialize HDF5 file for saving rollouts
    hdf5_file_path = os.path.join(rollout_hdf5_path, "rollout_data.h5")
    hdf5_file = h5py.File(hdf5_file_path, "w")
    data_grp = hdf5_file.require_group("data")
    compression = {"compression": "gzip", "compression_opts": 6}
    
    # Tracking variables
    steps = 0
    video = []
    n_evals = 0
    n_success = 0
    traj_count = 0
    total_steps = 0
    traj_data = []

    # Save initial observation for the first episode
    obs_processed = process_obs(obs, robot, batch_size=1)
    obs_processed = process_obs_dict(obs_processed, model.config.keys_to_modality)
    
    initial_step_data = dict()
    initial_step_data["obs"] = dict()
    for key, value in obs_processed.items():
        if isinstance(value, th.Tensor):
            initial_step_data["obs"][key] = value.squeeze(0) if value.dim() > 0 else value
        else:
            initial_step_data["obs"][key] = value
    traj_data.append(initial_step_data)

    breakpoint()
    for i in range(100000):
        print(i)
        obs = process_obs(obs, robot, batch_size=1)
        obs = process_obs_dict(obs, model.config.keys_to_modality)
        # breakpoint()
        
        start_time = time.time()
        action_model = model.get_action(obs, batched=True)
        end_time = time.time()
        print(f"Time taken: {end_time - start_time} seconds")
        
        # Prepare step data with all observation modalities
        step_data = dict()
        step_data["obs"] = dict()
        
        # Save all observation modalities (similar to DataPlaybackWrapper)
        # breakpoint()
        for key, value in obs.items():
            if isinstance(value, th.Tensor):
                step_data["obs"][key] = value[0]
            else:
                step_data["obs"][key] = value
        
        # Save action (take first element if batched)
        if isinstance(action_model, th.Tensor):
            if action_model.dim() > 1 and action_model.shape[0] > 1:
                step_data["actions"] = action_model[0]
            else:
                step_data["actions"] = action_model.squeeze(0) if action_model.dim() > 0 else action_model
        else:
            step_data["actions"] = action_model
        
        traj_data.append(step_data)
        # print(action_model)

        # Extract single action from batched output for environment step
        if isinstance(action_model, th.Tensor):
            if action_model.dim() > 1 and action_model.shape[0] > 1:
                action_single = action_model[0]
            else:
                action_single = action_model.squeeze(0) if action_model.dim() > 0 else action_model
        else:
            action_single = action_model[0] if isinstance(action_model, np.ndarray) and action_model.ndim > 1 else action_model

        # Convert to numpy for easier indexing
        if isinstance(action_single, th.Tensor):
            action_single = action_single.cpu().numpy()

        if len(action_single) == 3:
            action = np.zeros(robot.action_dim)
            action[robot.base_action_idx] = action_single
            action[robot.gripper_action_idx["right"]] = 1.0
            action[robot.gripper_action_idx["left"]] = 1.0
        else:
            action = action_single

        # Convert action to appropriate format for OmniGibson
        # OmniGibson expects actions as tensors or dicts
        if isinstance(action, np.ndarray):
            action = th.from_numpy(action).float()
        elif isinstance(action, th.Tensor):
            action = action.float()

        # Try to get images for visualization
        # OmniGibson observation format is nested dict: {robot_name: {sensor_name: {modality: data}}, ...}
        img = None
        if isinstance(obs, dict):
            # Recursively search for RGB images in nested observation structure
            def find_rgb_image(obs_dict):
                if not isinstance(obs_dict, dict):
                    return None
                # Check for direct rgb/image keys
                for key in ['rgb', 'image', 'camera_rgb']:
                    if key in obs_dict:
                        img_data = obs_dict[key]
                        if isinstance(img_data, th.Tensor):
                            img_data = img_data.cpu().numpy()
                        if isinstance(img_data, np.ndarray) and len(img_data.shape) >= 2:
                            return img_data
                # Recursively search nested dictionaries
                for value in obs_dict.values():
                    result = find_rgb_image(value)
                    if result is not None:
                        return result
                return None
            
            img = find_rgb_image(obs)
            # Normalize if needed
            if img is not None and img.max() > 1.0:
                img = img / 255.0

        if img is not None:
            video.append(img)
            for _ in range(5):
                cv2.imshow('img', img)
                cv2.waitKey(5)

        # OmniGibson returns 5-tuple: obs, reward, terminated, truncated, info
        obs, reward, terminated, truncated, info = env.step(action)

        # TODO: Make this systematic
        reward, terminated = update_env_retval(env, reward, terminated)
        print(f"Reward: {reward}, Terminated: {terminated}")
        
        # Add reward, terminated, truncated to the last step data
        if len(traj_data) > 0:
            traj_data[-1]["reward"] = reward
            traj_data[-1]["terminated"] = terminated
            traj_data[-1]["truncated"] = truncated
        
        steps += 1
        total_steps += 1

        # Check if episode is done (terminated or truncated)
        done = terminated or truncated

        if done or steps % 200 == 0:
            # Save current episode to HDF5
            if len(traj_data) > 0:
                traj_grp_name = f"demo_{traj_count}"
                print(f"Saving episode {traj_count} with {len(traj_data)} steps...")
                process_traj_to_hdf5(
                    traj_data=traj_data,
                    traj_grp_name=traj_grp_name,
                    nested_keys=("obs",),
                    data_grp=data_grp,
                    hdf5_file=hdf5_file,
                    compression=compression
                )
                traj_count += 1
                traj_data = []
                
                # Flush periodically (every 10 episodes)
                if traj_count % 1 == 0:
                    flush_current_file(hdf5_file)
                    print(f"Flushed HDF5 file after {traj_count} episodes")
            
            obs, info = reset()
            
            # Save initial observation for the new episode
            obs_processed = process_obs(obs, robot, batch_size=1)
            obs_processed = process_obs_dict(obs_processed, model.config.keys_to_modality)
            
            initial_step_data = dict()
            initial_step_data["obs"] = dict()
            for key, value in obs_processed.items():
                if isinstance(value, th.Tensor):
                    initial_step_data["obs"][key] = value.squeeze(0) if value.dim() > 0 else value
                else:
                    initial_step_data["obs"][key] = value
            traj_data.append(initial_step_data)
            
            steps = 0
            model.reset()

            n_evals += 1
            if done:
                n_success += 1

            if n_evals > 5:
                break

    print(f"Success rate: {n_success/n_evals}")
    # write_video(video, "test_og_output.mp4", fps=10)
        
    og.shutdown()
