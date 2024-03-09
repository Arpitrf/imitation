import h5py
import os
from collections import OrderedDict

def get_all_obs_keys_from_config(config):
    all_obs_keys = []
    for modality, obs_keys in config.obs.items():
        all_obs_keys.extend(obs_keys)
    return all_obs_keys

def get_obs_key_to_modality_from_config(config):
    obs_key_to_modality = {}
    for modality, obs_keys in config.obs.items():
        for obs_key in obs_keys:
            obs_key_to_modality[obs_key] = modality
    return obs_key_to_modality

def get_shape_metadata_from_dataset(dataset_path, all_obs_keys=None):
    """
    Retrieves shape metadata from dataset.

    Args:
        dataset_path (str): path to dataset
        all_obs_keys (list): list of all modalities used by the model. If not provided, all modalities
            present in the file are used.
        verbose (bool): if True, include print statements

    Returns:
        shape_meta (dict): shape metadata. Contains the following keys:

            :`'ac_dim'`: action space dimension
            :`'all_shapes'`: dictionary that maps observation key string to shape
            :`'all_obs_keys'`: list of all observation modalities used
            :`'use_images'`: bool, whether or not image modalities are present
            :`'use_depths'`: bool, whether or not depth modalities are present
    """

    shape_meta = {}

    # read demo file for some metadata
    dataset_path = os.path.expanduser(dataset_path)
    f = h5py.File(dataset_path, "r")
    demo_id = list(f["data"].keys())[0]
    demo = f["data/{}".format(demo_id)]

    # action dimension
    shape_meta['ac_dim'] = f["data/{}/actions".format(demo_id)].shape[1]

    obs_shape_meta = {}
    for k in sorted(all_obs_keys):
        obs_shape_meta[k] = demo["obs/{}".format(k)].shape[1:]

    shape_meta['obs_shape'] = obs_shape_meta
    f.close()

    return shape_meta