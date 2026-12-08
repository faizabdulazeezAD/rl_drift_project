import gymnasium as gym
import pandas as pd
import numpy as np

#environment setup for agent
env = gym.make("CartPole-v1")

num_steps = 5000

data = []

obs, _ = env.reset()

for step in range(num_steps):

    # random action 
    action = env.action_space.sample()

    next_obs, reward, terminated, truncated, info = env.step(action)

    # store transition
    data.append({
        "o_t": obs.tolist(),
        "a_t": action,
        "o_t1": next_obs.tolist(),
        "reward": reward
    })

    obs = next_obs

    if terminated or truncated:
        obs, _ = env.reset()

env.close()

df = pd.DataFrame(data)

df.to_csv("data/transitions.csv", index=False)

print("Dataset saved. Number of transitions:", len(df))