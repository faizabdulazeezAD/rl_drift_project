import gymnasium as gym
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium import logger

import numpy as np


class CartPoleEnvWithWind(CartPoleEnv):
    """CartPole environment with added wind force"""

    def __init__(self, force_mag=10.0, wind_mag=0.0, **kwargs):
        """
        Initialize CartPole with wind

        Args:
            force_mag: Magnitude of applied force
            wind_mag: Wind magnitude (should be in [-5, 5])
        """
        super().__init__(**kwargs)
        self.force_mag = force_mag

        assert -5 <= wind_mag <= 5, "Wind magnitude should be within [-5, 5]"
        self.wind_mag = wind_mag

    def step(self, action):
        assert self.action_space.contains(action), (
            f"{action!r} ({type(action)}) invalid"
        )
        assert self.state is not None, "Call reset before using step method."

        x, x_dot, theta, theta_dot = self.state
        force = self.force_mag if action == 1 else -self.force_mag

        costheta = np.cos(theta)
        sintheta = np.sin(theta)

        # add wind force to the dynamics
        temp = (
            force
            + self.polemass_length * np.square(theta_dot) * sintheta
            + self.wind_mag
        ) / self.total_mass

        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length
            * (4.0 / 3.0 - self.masspole * np.square(costheta) / self.total_mass)
        )

        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        # Physics update
        if self.kinematics_integrator == "euler":
            x = x + self.tau * x_dot
            x_dot = x_dot + self.tau * xacc
            theta = theta + self.tau * theta_dot
            theta_dot = theta_dot + self.tau * thetaacc
        else:
            x_dot = x_dot + self.tau * xacc
            x = x + self.tau * x_dot
            theta_dot = theta_dot + self.tau * thetaacc
            theta = theta + self.tau * theta_dot

        self.state = np.array((x, x_dot, theta, theta_dot), dtype=np.float64)

        # Check termination
        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )

        # Reward logic
        if not terminated:
            reward = 0.0 if self._sutton_barto_reward else np.cos(theta)
        elif self.steps_beyond_terminated is None:
            self.steps_beyond_terminated = 0
            reward = -1.0 if self._sutton_barto_reward else np.cos(theta)
        else:
            if self.steps_beyond_terminated == 0:
                logger.warn(
                    "You are calling step() after termination. Reset environment."
                )
            self.steps_beyond_terminated += 1
            reward = -1.0 if self._sutton_barto_reward else 0.0

        return np.array(self.state, dtype=np.float32), reward, terminated, False, {}


# Register the new environment
gym.register(
    id="CartPoleWithWind-v1",
    entry_point="environments.cartpole:CartPoleEnvWithWind",
    max_episode_steps=500,
)