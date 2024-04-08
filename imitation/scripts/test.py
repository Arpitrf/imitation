import numpy as np
from imitation.algo.bc_rnn import BC_RNN
from imitation.algo.diffusion_policy import DiffusionPolicy
from imitation.algo.bc_transformer import BCTransformer
import torch
import cv2
from imitation.utils.vis_utils import get_saliency_maps, write_video

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, default=None)
    args = parser.parse_args()

    import h5py
    f = h5py.File("/home/shivin/Desktop/imitation/data/color_lift_n300_fixed_sides_random_init.h5", 'r')['data']
    object_pos = []
    for demo in f.keys():
        object_pos.append(
            {
                'cube_red': {
                    'pos': f[demo]['obs']['object-state'][:][0, :3],
                    'quat': f[demo]['obs']['object-state'][:][0, 3:7]
                },
                'cube_green': {
                    'pos': f[demo]['obs']['object-state'][:][0, 7:10],
                    'quat': f[demo]['obs']['object-state'][:][0, 10:14]
                },

            }
        )

    # Load the module
    model = BCTransformer.load_weights(args.ckpt)
    # model = DiffusionPolicy.load_weights(args.ckpt)
    # model = BC_RNN.load_weights(args.ckpt)

    import robosuite as suite
    from l2l.config.env.robosuite.color_lift import env_config
    # from l2l.config.env.robosuite.camera_color_pnp_imitation import env_config
    # initialize the task
    env = suite.make(
        **env_config
    )
    obs = env.reset()

    # Get action limits
    low, high = env.action_spec

    # do visualization
    steps = 0

    video = []
    for i in range(10000):
        action = model.get_action(obs)#np.random.uniform(low, high)

        saliency_maps = list(get_saliency_maps(model, obs).values())
        img = np.concatenate(saliency_maps, axis=1)
        img = np.concatenate([img, obs['sideview_image'].astype(np.uint8)], axis=1)
        # img = np.concatenate([obs['agentview_image']/255, obs['sideview_image']/255], axis=1)

        video.append(img)
        cv2.imshow('img', img)
        cv2.waitKey(1)

        obs, reward, done, _ = env.step(action)
        
        for k in obs:
            if 'image' in k:
                obs[k] = obs[k].astype(np.uint8)

        steps += 1

        if done or steps%60==0:
            obs = env.reset()
            steps = 0
            model.reset()


            # random_init = np.random.choice(object_pos)
            # env.sim.data.set_joint_qpos(env.cubeA.joints[0], np.concatenate([np.array(random_init['cube_red']['pos']), np.array(random_init['cube_red']['quat'])]))
            # env.sim.data.set_joint_qpos(env.cubeB.joints[0], np.concatenate([np.array(random_init['cube_green']['pos']), np.array(random_init['cube_green']['quat'])]))
            
            # obs, reward, done, _ = env.step(np.zeros_like(low))
            if i > 600:
                break

    # write_video(video, "color_lift_transformer_with_saliency.mp4")