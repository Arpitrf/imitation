import numpy as np

from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import MultiTableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import UniformRandomSampler, SequentialCompositeSampler
from robosuite.utils.transform_utils import convert_quat
import cv2

class ColorLift(SingleArmEnv):

    def __init__(
        self,
        robots,
        env_configuration="default",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        table_full_size=(0.8, 0.8, 0.05),
        table_friction=(1.0, 5e-3, 1e-4),
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        horizon=1000,
        ignore_done=False,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
        camera_segmentations=None,  # {None, instance, class, element}
        renderer="mujoco",
        renderer_config=None,
    ):
        # settings for table top
        self.table_full_size = table_full_size
        self.table_friction = table_friction
        self.table_offset = np.array([(0, 0.6, 0.8), (0, -0.6, 0.8)])

        # reward configuration
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping

        # whether to use ground-truth object states
        self.use_object_obs = use_object_obs

        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            mount_types="default",
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=render_gpu_device_id,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=camera_segmentations,
            renderer=renderer,
            renderer_config=renderer_config,
        )

    def reward(self, action):
        return 0

    def staged_rewards(self):
        """
        Helper function to calculate staged rewards based on current physical states.

        Returns:
            3-tuple:

                - (float): reward for reaching and grasping
                - (float): reward for lifting and aligning
                - (float): reward for stacking
        """
        return 0, 0, 0

    def _load_model(self):
        """
        Loads an xml model, puts it in self.model
        """
        super()._load_model()

        # Adjust base pose accordingly
        xpos = list(self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0]))
        xpos[1] += 0.6
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = MultiTableArena(
            table_full_sizes=self.table_full_size,
            table_frictions=self.table_friction,
            table_offsets=self.table_offset,
        )

        # Arena always gets set to zero origin
        mujoco_arena.set_origin([0, 0, 0])

        mujoco_arena.set_camera(
            camera_name="agentview",
            pos=[0.5, 0.6, 1.35],
            quat=[0.653, 0.271, 0.271, 0.653]
        )

        mujoco_arena.set_camera(
            camera_name="sideview",
            pos=[0, 0, 1.35],
            quat=[0.0043953401036560535, -0.01594211906194687, -0.3870881199836731, -0.9218944311141968]
        )

        mujoco_arena.set_camera(
            camera_name="activeview",
            pos=[1., 0, 1.45],
            quat=[0.581, 0.405, 0.405, 0.581]
        )

        # initialize objects of interest
        tex_attrib = {
            "type": "cube",
        }
        mat_attrib = {
            "texrepeat": "1 1",
            "specular": "0.4",
            "shininess": "0.1",
        }
        redwood = CustomMaterial(
            texture="WoodRed",
            tex_name="redwood",
            mat_name="redwood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        greenwood = CustomMaterial(
            texture="WoodGreen",
            tex_name="greenwood",
            mat_name="greenwood_mat",
            tex_attrib=tex_attrib,
            mat_attrib=mat_attrib,
        )
        self.cubeA = BoxObject(
            name="cubeA",
            size_min=[0.02, 0.02, 0.02],
            size_max=[0.02, 0.02, 0.02],
            rgba=[1, 0, 0, 1],
            material=redwood,
        )
        self.cubeB = BoxObject(
            name="cubeB",
            size_min=[0.02, 0.02, 0.02],
            size_max=[0.02, 0.02, 0.02],
            rgba=[0, 1, 0, 1],
            material=greenwood,
        )
        
        self.pick_red_cube = np.random.rand() >= 0.5
        self.cube_reference = BoxObject(
            name="cube_reference",
            size_min=[0.02, 0.02, 0.02],
            size_max=[0.02, 0.02, 0.02],
            rgba=[1, 0, 0, 1] if self.pick_red_cube else [0, 1, 0, 1],
            material=redwood if self.pick_red_cube else greenwood,
        )

        self.placement_initializer = self.placement_initializer = SequentialCompositeSampler(name="ObjectSampler")
        
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="ObjectSampler-cubeA",
                mujoco_objects=self.cubeA,
                x_range=[-0.08, 0.08],
                y_range=[-0.15, 0.15],
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset[0],
                z_offset=0.01,
        ))
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="ObjectSampler-cubeB",
                mujoco_objects=self.cubeB,
                x_range=[-0.08, 0.08],
                y_range=[-0.15, 0.15],
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset[0],
                z_offset=0.01,
        ))
        self.placement_initializer.append_sampler(
            UniformRandomSampler(
                name="ObjectSampler-cube_reference",
                mujoco_objects=self.cube_reference,
                x_range=[-0.08, 0.08],
                y_range=[-0.08, 0.08],
                rotation=None,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset[1],
                z_offset=0.01,
        ))


        mujoco_objects = [self.cubeA, self.cubeB, self.cube_reference]
        # task includes arena, robot, and objects of interest
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=mujoco_objects,
        )

    def _setup_references(self):
        """
        Sets up references to important components. A reference is typically an
        index or a list of indices that point to the corresponding elements
        in a flatten array, which is how MuJoCo stores physical simulation data.
        """
        super()._setup_references()

        # Additional object references from this env
        self.cubeA_body_id = self.sim.model.body_name2id(self.cubeA.root_body)
        self.cubeB_body_id = self.sim.model.body_name2id(self.cubeB.root_body)

    def _reset_internal(self):
        """
        Resets simulation internal configurations.
        """
        super()._reset_internal()

        # Reset all object positions using initializer sampler if we're not directly loading from an xml
        if not self.deterministic_reset:

            # Sample from the placement initializer for all objects
            object_placements = self.placement_initializer.sample()

            # Loop through all objects and reset their positions
            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))
    
    def _setup_observables(self):
        """
        Sets up observables to be used for this environment. Creates object-based observables if enabled

        Returns:
            OrderedDict: Dictionary mapping observable names to its corresponding Observable object
        """
        observables = super()._setup_observables()

        # low-level object information
        if self.use_object_obs:
            # Get robot prefix and define observables modality
            pf = self.robots[0].robot_model.naming_prefix
            modality = "object"

            # position and rotation of the first cube
            @sensor(modality=modality)
            def cubeA_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.cubeA_body_id])

            @sensor(modality=modality)
            def cubeA_quat(obs_cache):
                return convert_quat(np.array(self.sim.data.body_xquat[self.cubeA_body_id]), to="xyzw")

            @sensor(modality=modality)
            def cubeB_pos(obs_cache):
                return np.array(self.sim.data.body_xpos[self.cubeB_body_id])

            @sensor(modality=modality)
            def cubeB_quat(obs_cache):
                return convert_quat(np.array(self.sim.data.body_xquat[self.cubeB_body_id]), to="xyzw")

            @sensor(modality=modality)
            def gripper_to_cubeA(obs_cache):
                return (
                    obs_cache["cubeA_pos"] - obs_cache[f"{pf}eef_pos"]
                    if "cubeA_pos" in obs_cache and f"{pf}eef_pos" in obs_cache
                    else np.zeros(3)
                )

            @sensor(modality=modality)
            def gripper_to_cubeB(obs_cache):
                return (
                    obs_cache["cubeB_pos"] - obs_cache[f"{pf}eef_pos"]
                    if "cubeB_pos" in obs_cache and f"{pf}eef_pos" in obs_cache
                    else np.zeros(3)
                )

            @sensor(modality=modality)
            def cubeA_to_cubeB(obs_cache):
                return (
                    obs_cache["cubeB_pos"] - obs_cache["cubeA_pos"]
                    if "cubeA_pos" in obs_cache and "cubeB_pos" in obs_cache
                    else np.zeros(3)
                )
            
            @sensor(modality=modality)
            def reference_cube_id(obs_cache):
                return np.array([int(self.pick_red_cube)])

            sensors = [cubeA_pos, cubeA_quat, cubeB_pos, cubeB_quat, gripper_to_cubeA, gripper_to_cubeB, cubeA_to_cubeB, reference_cube_id]
            names = [s.__name__ for s in sensors]

            # Create observables
            for name, s in zip(names, sensors):
                observables[name] = Observable(
                    name=name,
                    sensor=s,
                    sampling_rate=self.control_freq,
                )

        return observables

    def _check_success(self):
        """
        Check if blocks are stacked correctly.

        Returns:
            bool: True if blocks are correctly stacked
        """
        cube_height = self.sim.data.body_xpos[self.cubeA_body_id][2] if self.pick_red_cube else self.sim.data.body_xpos[self.cubeB_body_id][2]
        table_height = self.model.mujoco_arena.table_offsets[0][2]

        # cube is higher than the table top above a margin
        return cube_height > table_height + 0.1

    def visualize(self, vis_settings):
        """
        In addition to super call, visualize gripper site proportional to the distance to the cube.

        Args:
            vis_settings (dict): Visualization keywords mapped to T/F, determining whether that specific
                component should be visualized. Should have "grippers" keyword as well as any other relevant
                options specified.
        """
        # Run superclass method first
        super().visualize(vis_settings=vis_settings)

        # Color the gripper visualization site according to its distance to the cube
        if vis_settings["grippers"]:
            self._visualize_gripper_to_target(gripper=self.robots[0].gripper, target=self.cubeA)

    def _check_grasp_tolerant(self, gripper, object_geoms):
        """
        Tolerant version of check grasp function - often needed for checking grasp with Shapenet mugs.

        TODO: only tested for panda, update for other robots.
        """
        check_1 = self._check_grasp(gripper=gripper, object_geoms=object_geoms)

        check_2 = self._check_grasp(gripper=["gripper0_finger1_collision", "gripper0_finger2_pad_collision"], object_geoms=object_geoms)

        check_3 = self._check_grasp(gripper=["gripper0_finger2_collision", "gripper0_finger1_pad_collision"], object_geoms=object_geoms)

        return check_1 or check_2 or check_3
    
    def reset(self):
        obs = super().reset()
        for k in obs.keys():
            if 'image' in k:
                obs[k] = np.flip(cv2.resize(cv2.cvtColor(obs[k], cv2.COLOR_RGB2BGR).astype(float), (84, 84)), 0)
                    
        return obs

    def step(self, action):
        obs, reward, done, info = super().step(action)

        for k in obs.keys():
            if 'image' in k:
                obs[k] = np.flip(cv2.resize(cv2.cvtColor(obs[k], cv2.COLOR_RGB2BGR).astype(float), (84, 84)), 0)
                # obs[k] = cv2.resize(obs[k], (84, 84))
                # obs[k] = cv2.cvtColor(obs[k].astype(np.uint8), cv2.COLOR_BGR2RGB)
                
        return obs, reward, self._check_success(), info

if __name__ == "__main__":
    from imitation.algo.bc_rnn import BC_RNN_GMM
    from imitation.algo.diffusion_policy import DiffusionPolicy

    # Load the module
    model = DiffusionPolicy.load_weights("/home/shivin/Desktop/imitation/experiments/bc_rnn_gmm_n300_normalized_task_id_eye_in_hand_no_noise/weights/weights_ep600.pth")
    
    import robosuite as suite
    from robosuite.controllers import load_controller_config
    # initialize the task
    env = suite.make(
        env_name="ColorLift",
        robots="Panda",
        controller_configs=load_controller_config(default_controller="OSC_POSITION"),
        has_renderer=True,
        has_offscreen_renderer=True,
        ignore_done=True,
        use_camera_obs=True,
        control_freq=10,
        camera_names=["agentview", "sideview", "robot0_eye_in_hand"],
    )
    obs = env.reset()

    # Get action limits
    low, high = env.action_spec

    # do visualization
    steps = 0
    for i in range(10000):
        obs['reference_cube_id'] = np.reshape(obs['reference_cube_id'], (1,))
        action = model.get_action(obs)#np.random.uniform(low, high)
        obs, reward, done, _ = env.step(action)
        
        for k in obs:
            if 'image' in k:
                obs[k] = obs[k].astype(np.uint8)

        img = np.concatenate([obs['agentview_image']/255, obs['sideview_image']/255], axis=1)
        cv2.imshow('img', img)
        cv2.waitKey(5)
        steps += 1

        if done or steps%100==0:
            obs = env.reset()
            steps = 0
            model.reset()