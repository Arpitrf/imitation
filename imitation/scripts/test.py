import numpy as np
from imitation.algo.bc_rnn import BC_RNN_GMM
from imitation.algo.diffusion_policy import DiffusionPolicy
import torch
import cv2
from imitation.utils.vis_utils import get_saliency_maps

if __name__ == "__main__":

    # Load the module
    # model = DiffusionPolicy.load_weights("/home/shivin/Desktop/imitation/experiments/bc_rnn_gmm_n300_normalized_task_id_eye_in_hand_no_noise/weights/weights_ep600.pth")
    model = BC_RNN_GMM.load_weights("/home/shivin/Desktop/imitation/experiments/weights_ep100.pth")

    import robosuite as suite
    from l2l.config.env.robosuite.color_lift import env_config
    # initialize the task
    env = suite.make(
        **env_config
    )
    obs = env.reset()

    # Get action limits
    low, high = env.action_spec

    # do visualization
    steps = 0
    for i in range(10000):
        action = model.get_action(obs)#np.random.uniform(low, high)

        saliency_maps = list(get_saliency_maps(model, obs).values())
        img = np.concatenate(saliency_maps, axis=1)
        # img = np.concatenate([obs['agentview_image']/255, obs['sideview_image']/255], axis=1)
        cv2.imshow('img', img)
        cv2.waitKey(3)

        obs, reward, done, _ = env.step(action)
        
        for k in obs:
            if 'image' in k:
                obs[k] = obs[k].astype(np.uint8)

        steps += 1

        if done or steps%50==0:
            obs = env.reset()
            steps = 0
            model.reset()