import gymnasium as gym
from gymnasium.envs.classic_control.mountain_car import MountainCarEnv

import numpy as np


class MountainCarWithForce(MountainCarEnv):

    def __init__(self, drift_force=0.0, **kwargs):
        super().__init__(**kwargs)

        self.drift_force = drift_force

    def step(self, action):

        assert self.action_space.contains(action)

        position, velocity = self.state

        # normal MountainCar physics
        force = (action - 1) * self.force

        # ADD DRIFT FORCE
        force += self.drift_force

        velocity += force + np.cos(3 * position) * (-self.gravity)

        velocity = np.clip(
            velocity,
            -self.max_speed,
            self.max_speed
        )

        position += velocity

        position = np.clip(
            position,
            self.min_position,
            self.max_position
        )

        if position == self.min_position and velocity < 0:
            velocity = 0

        terminated = bool(
            position >= self.goal_position
            and velocity >= self.goal_velocity
        )

        reward = -1.0

        self.state = (position, velocity)

        return (
            np.array(self.state, dtype=np.float32),
            reward,
            terminated,
            False,
            {}
        )



gym.register(
    id="MountainCarWithForce-v0",
    entry_point="environments.mountaincar:MountainCarWithForce",
    max_episode_steps=200,
)