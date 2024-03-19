import cv2
import torch
import numpy as np

def get_saliency_maps(model, obs):
    action = model.get_action(obs)
    keys_to_modality = model.config.keys_to_modality
    image_keys = []
    for k in keys_to_modality:
        if keys_to_modality[k] == 'rgb':
            image_keys.append(k)

    original_images = {k: obs[k] for k in image_keys}

    obs = model.preprocess_obs(obs)

    # generate saliency map
    for k in image_keys:
        obs[k] = obs[k].clone().detach().requires_grad_(True)

    model.zero_grad()
    model.eval()
    # Forward pass
    pred = model({'obs': obs})
    loss = model.compute_loss({'actions': torch.tensor(action).unsqueeze(0)}, pred).total

    # Backward pass
    loss.backward()

    # Get saliency map
    saliency_dict = {}
    for k in image_keys:
        saliency = torch.max(obs[k].grad.data.abs(), dim=1)[0].cpu().numpy()
        saliency = obs[k].grad.data.abs()[0].cpu().numpy()

        # Normalize the saliency map for visualization
        saliency = (saliency - np.min(saliency)) / (np.max(saliency) - np.min(saliency))
        saliency = np.uint8(255 * saliency).transpose(1, 2, 0)  # Scale up to 255
        # saliency = cv2.applyColorMap(saliency, cv2.COLORMAP_DEEPGREEN)

        saliency = np.array(0.5 * saliency + 0.5 * original_images[k].astype(np.uint8)).astype(np.uint8)

        saliency_dict[k] = saliency

    return saliency_dict
