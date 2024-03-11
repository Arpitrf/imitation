from importlib.machinery import SourceFileLoader
from imitation.algo.bc_rnn import BC_RNN_GMM
from imitation.utils.file_utils import get_all_obs_keys_from_config, get_shape_metadata_from_dataset

if __name__ == "__main__":
    # Load the module
    model = BC_RNN_GMM.load_weights("/home/shivin/Desktop/imitation/experiments/testing2/weights/weights_ep5.pth")

    print(model)