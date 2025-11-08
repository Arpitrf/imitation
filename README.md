# Imitation
A lightweight repository for imitation learning.

## Installation

```
conda create -n imitation python=3.10
git clone https://github.com/ShivinDass/imitation.git
cd imitation
pip install -r requirements.txt
pip install -e .
```

## Getting Started
This repository follows the hdf5 data format from robomimic. To get started, you can use existing datasets from robosuite and LIBERO directly or convert your own datasets to the correct format.

Choose model config folder at ```config/model/``` and specify the data path and output directory.
```
python scripts/train.py --exp_name debug --config config/model/flow_policy_config.py
```


## TODOs
- Data parallel
- Language modality

## Citation
```
@software{dass2024imitation,
  author = {Dass, Shivin},
  title = {Imitation: A lightweight repository for imitation learning},
  url = {https://github.com/ShivinDass/imitation/},
  version = {1.0.0},
  year = {2024}
}
```