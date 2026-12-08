import gymnasium as gym
import pandas as pd
import numpy as np

from huggingface_sb3 import load_from_hub
from stable_baselines3 import DQN


# To Load trained agent

checkpoint = load_from_hub(
    repo_id="sb3/dqn-CartPole-v1",
    filename="dqn-CartPole-v1.zip",
)

agent = DQN.load(checkpoint)

# Create environment
env = gym.make("CartPole-v1")

num_steps = 5000
data = []

obs, _ = env.reset()

# Collect transitions
for step in range(num_steps):

    # I am using the  trained policy instead of random
    action, _ = agent.predict(obs)

    next_obs, reward, terminated, truncated, info = env.step(action)

    data.append({
        "o_t": obs.tolist(),
        "a_t": int(action),
        "o_t1": next_obs.tolist(),
        "reward": reward
    })

    obs = next_obs

    if terminated or truncated:
        obs, _ = env.reset()

env.close()

# For Saving dataset

df = pd.DataFrame(data)
df.to_csv("data/agent_transitions.csv", index=False)

print("Collected transitions using trained agent:", len(df))