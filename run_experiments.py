import gymnasium as gym
import pandas as pd
import numpy as np

from huggingface_sb3 import load_from_hub
from stable_baselines3 import DQN

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import environments.cartpole


# LOAD TRAINED AGENT
checkpoint = load_from_hub(
    repo_id="sb3/dqn-CartPole-v1",
    filename="dqn-CartPole-v1.zip",
)

agent = DQN.load(checkpoint)


# NORMAL ENVIRONMENT DATA
normal_env = gym.make("CartPole-v1")

normal_data = []

obs, _ = normal_env.reset()

for step in range(5000):

    action, _ = agent.predict(obs)

    next_obs, reward, terminated, truncated, info = normal_env.step(action)

    delta_o = (next_obs - obs).tolist()

    normal_data.append({
        "o_t": obs.tolist(),
        "a_t": int(action),
        "delta_o": delta_o,
        "reward": reward,
        "label": 0
    })

    obs = next_obs

    if terminated or truncated:
        obs, _ = normal_env.reset()

normal_env.close()

# WIND VALUES TO TEST
wind_values = [2.0, 0.5, 0.2, 0.1, 0.05]

results = []

# RUNNNING THE  EXPERIMENTS

for wind in wind_values:

    print(f"\nRunning experiment for wind = {wind}")

    drift_env = gym.make("CartPoleWithWind-v1", wind_mag=wind)

    drift_data = []

    obs, _ = drift_env.reset()

    for step in range(5000):

        action, _ = agent.predict(obs)

        next_obs, reward, terminated, truncated, info = drift_env.step(action)

        delta_o = (next_obs - obs).tolist()

        drift_data.append({
            "o_t": obs.tolist(),
            "a_t": int(action),
            "delta_o": delta_o,
            "reward": reward,
            "label": 1
        })

        obs = next_obs

        if terminated or truncated:
            obs, _ = drift_env.reset()

    drift_env.close()

    # combine datasets
    df = pd.DataFrame(normal_data + drift_data)

    X_baseline = []
    X_reward = []

    for _, row in df.iterrows():

        baseline_features = (
            row["o_t"]
            + [row["a_t"]]
            + row["delta_o"]
        )

        reward_features = (
            row["o_t"]
            + [row["a_t"]]
            + row["delta_o"]
            + [row["reward"]]
        )

        X_baseline.append(baseline_features)
        X_reward.append(reward_features)

    X_baseline = np.array(X_baseline)
    X_reward = np.array(X_reward)

    y = df["label"].values

    # split data
    Xb_train, Xb_test, y_train, y_test = train_test_split(
        X_baseline, y,
        test_size=0.2,
        random_state=42
    )

    Xr_train, Xr_test, _, _ = train_test_split(
        X_reward, y,
        test_size=0.2,
        random_state=42
    )

    # baseline model
    baseline_model = SVC(kernel="rbf")
    baseline_model.fit(Xb_train, y_train)

    baseline_pred = baseline_model.predict(Xb_test)

    baseline_acc = accuracy_score(y_test, baseline_pred)

    # reward model
    reward_model = SVC(kernel="rbf")
    reward_model.fit(Xr_train, y_train)

    reward_pred = reward_model.predict(Xr_test)

    reward_acc = accuracy_score(y_test, reward_pred)

    # save results
    results.append({
        "wind": wind,
        "baseline_accuracy": baseline_acc,
        "reward_accuracy": reward_acc
    })
# RESULTS TABLE

results_df = pd.DataFrame(results)

print("\nFINAL RESULTS:")
print(results_df)

results_df.to_csv("data/experiment_results.csv", index=False)

print("\nResults saved to data/experiment_results.csv")