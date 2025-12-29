# Q-Function Training for Monte Carlo Returns

This implementation provides a Q-function training system that learns from Monte Carlo returns computed from rollout data.

## Overview

The Q-function `Q(s, a)` predicts the expected return (cumulative reward) for a given state-action pair. It uses:
- **Observation Encoder**: ResNet18-based vision encoder + low-dim encoder (same as FlowPolicy)
- **Q-Head**: MLP that takes concatenated observation features and actions, outputs scalar Q-value
- **Training Data**: Rollout episodes filtered to only successful ones (terminal reward = 1.0)

## Architecture Options

Three Q-head architectures are supported:

1. **Standard** (`q_head_type='standard'`): Simple MLP with concatenated [obs_features, action]
2. **Dueling** (`q_head_type='dueling'`): Separates value V(s) and advantage A(s,a) streams
3. **Residual** (`q_head_type='residual'`): Deep network with residual connections

## Files Created

1. **`imitation/algo/q_function.py`**: QFunction class inheriting from BaseAlgo
2. **`imitation/data/q_dataset.py`**: QDataset for loading rollout data and computing returns
3. **`imitation/config/model/q_function_config.py`**: Configuration file
4. **`imitation/scripts/train_q_function.py`**: Training script with comprehensive metrics

## Usage

### 1. Prepare Rollout Data

Ensure your rollout data is in HDF5 format with structure:
```
data/
  demo_0/
    obs/
      external_sensor0_rgb: (T, C, H, W)
      right_eef_pos: (T, 3)
      ...
    actions: (T, action_dim) or (T, action_horizon, action_dim)
    reward: (T,)
    terminated: (T,)  # Should have 1.0 at end for successful episodes
```

### 2. Configure

Edit `imitation/config/model/q_function_config.py`:
- Set `data_config.data` to point to your rollout HDF5 file(s)
- Adjust `action_horizon` if using action sequences
- Choose Q-head architecture (`q_head_type`)
- Adjust hyperparameters (learning rate, batch size, etc.)

### 3. Train

```bash
python imitation/scripts/train_q_function.py \
    --config imitation/config/model/q_function_config.py \
    --exp_name qfunction_standard_run1
```

## Metrics

The training script tracks:

- **MSE**: Mean Squared Error between predicted and actual returns
- **MAE**: Mean Absolute Error
- **Correlation**: Pearson correlation coefficient
- **R²**: Coefficient of determination
- **Quantile Errors**: Errors at different quantiles (0.1, 0.25, 0.5, 0.75, 0.9)

## Key Features

1. **Monte Carlo Returns**: Computes `G_t = sum_{k=t}^{T-1} γ^{k-t} * r_k` with configurable discount factor
2. **Successful Episode Filtering**: Only uses episodes ending with terminal reward = 1.0
3. **Action Normalization**: Supports both Gaussian and bound normalization
4. **Action Horizon Support**: Handles both single-step (horizon=1) and multi-step actions
5. **Observation Encoder Reuse**: Uses same encoder architecture as FlowPolicy for consistency

## Architecture Recommendations

Based on SOTA literature:

- **Standard MLP**: Good baseline, simple and effective
- **Dueling Architecture**: Better for value estimation, more stable learning
- **Layer Normalization**: Recommended for stability
- **Hidden Dimensions**: [256, 256, 256] is a good starting point

## Configuration Options

### Q-Head Types

- `standard`: Concatenate obs and action, pass through MLP
- `dueling`: Separate V(s) and A(s,a) streams, combine as Q = V + A
- `residual`: Deep network with residual connections

### Hyperparameters

- `q_head_hidden`: List of hidden layer dimensions
- `q_head_activation`: Activation function (default: ReLU)
- `q_head_normalization`: Normalization layer (None, LayerNorm, BatchNorm1d)

## Notes

- The observation encoder is trained from scratch (not shared with FlowPolicy)
- Actions are normalized using the same normalization as FlowPolicy
- Discount factor defaults to 1.0 (pure Monte Carlo), but can be changed
- Only successful episodes (terminal reward = 1.0) are used for training

