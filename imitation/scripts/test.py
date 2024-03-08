from importlib.machinery import SourceFileLoader
from imitation.algo.bc_rnn import BC_RNN_GMM
from imitation.utils.file_utils import get_all_obs_keys_from_config, get_shape_metadata_from_dataset

if __name__ == "__main__":
    # Load the module
    config = SourceFileLoader("test", "imitation/config/bc_rnn_config.py").load_module().config
    
    train_config = config.train_config
    observation_config = config.observation_config
    policy_config = config.policy_config

    obs_keys = get_all_obs_keys_from_config(observation_config)
    shape_meta = get_shape_metadata_from_dataset(train_config.data[0], all_obs_keys=obs_keys)

    model = BC_RNN_GMM(policy_config, observation_config, shape_meta)
    print(model)