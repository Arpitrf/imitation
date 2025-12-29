import cv2
import numpy as np
import torch.nn.functional as F
import torch

def get_processed_shape(obs_modality, input_shape):

    return list(process_obs(obs=np.zeros(input_shape), modality=obs_modality).shape)

def process_obs(obs, modality):
    if modality == 'low_dim':
        return obs
    elif modality == 'rgb':
        return batch_image_hwc_to_chw(obs)/255.0
    elif modality == 'depth':
        assert obs.max() <= 1, "depth is not normalized"
        return batch_image_hwc_to_chw(obs)
    else:
        raise ValueError(f"Modality {modality} not supported")
    
def process_obs_dict(obs_dict, obs_to_modality):
    processed_obs_dict = {}
    for k, obs in obs_dict.items():
        if k not in obs_to_modality:
            continue
        processed_obs_dict[k] = process_obs(obs, obs_to_modality[k])

    return processed_obs_dict

def batch_image_hwc_to_chw(im):
    # remove later
    # resize to 256x256
    # try:
    #     size = (256, 256)
    #     is_torch = torch.is_tensor(im)
    #     is_numpy = isinstance(im, np.ndarray)

    #     assert is_torch or is_numpy, "Input must be numpy array or torch tensor"
    #     assert im.ndim == 5, "Expected shape [B, T, H, W, C]"

    #     # Drop alpha channel if needed
    #     if im.shape[-1] > 3:
    #         im = im[..., :3]

    #     B, T, H, W, C = im.shape

    #     if is_torch:
    #         # Torch path (GPU-safe, differentiable)
    #         im = im.permute(0, 1, 4, 2, 3)          # [B, T, C, H, W]
    #         im = im.reshape(B * T, C, H, W)         # [B*T, C, H, W]

    #         im = F.interpolate(
    #             im,
    #             size=size,
    #             mode="bilinear",
    #             align_corners=False
    #         )

    #         im = im.reshape(B, T, C, *size)
    #         im = im.permute(0, 1, 3, 4, 2)          # [B, T, H, W, C]

    #         return im

    #     else:
    #         # NumPy path (CPU, OpenCV)
    #         out = np.empty((B, T, size[0], size[1], 3), dtype=im.dtype)

    #         for b in range(B):
    #             for t in range(T):
    #                 out[b, t] = cv2.resize(im[b, t], size)

    #         return out
    # except Exception as e:
    #     print(f"Error resizing image: {e}")
    #     breakpoint()

    start_dims = np.arange(len(im.shape) - 3).tolist()
    s = start_dims[-1] if len(start_dims) > 0 else -1
    if isinstance(im, np.ndarray):
        return im.transpose(start_dims + [s + 3, s + 1, s + 2])
    else:
        return im.permute(start_dims + [s + 3, s + 1, s + 2])