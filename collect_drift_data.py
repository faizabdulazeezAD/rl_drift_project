import gymnasium as gym
import pandas as pd

from huggingface_sb3 import load_from_hub
from stable_baselines3 import DQN

# load trained agent
checkpoint = load_from_hub(
    repo_id="sb3/dqn-CartPole-v1",
    filename="dqn-CartPole-v1.zip",
)

agent = DQN.load(checkpoint)

# importing custom environment with drift  
import environments.cartpole  

# creates drift environment with wind disturbance
env = gym.make("CartPoleWithWind-v1", wind_mag=0.1)

num_steps = 5000
data = []

obs, _ = env.reset()

for step in range(num_steps):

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

df = pd.DataFrame(data)
df.to_csv("data/drift_transitions.csv", index=False)

print("Drift dataset collected:", len(df))