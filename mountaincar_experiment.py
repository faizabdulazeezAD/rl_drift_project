import gymnasium as gym
import pandas as pd
import numpy as np

from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import environments.mountaincar


# RANDOM POLICY, I AM JUST uSING A simple MountainCar ENVIRONMENT TO TEST THE SVM APPROACH

def collect_data(env, label, steps=5000):

    data = []

    obs, _ = env.reset()

    for _ in range(steps):

        action = env.action_space.sample()

        next_obs, reward, terminated, truncated, info = env.step(action)

        delta_o = (next_obs - obs).tolist()

        data.append({
            "o_t": obs.tolist(),
            "a_t": int(action),
            "delta_o": delta_o,
            "reward": reward,
            "label": label
        })

        obs = next_obs

        if terminated or truncated:
            obs, _ = env.reset()

    return data


# NORMAL ENV
normal_env = gym.make("MountainCar-v0")

# DRIFT ENV
drift_env = gym.make(
    "MountainCarWithForce-v0",
    drift_force=0.001
)

normal_data = collect_data(normal_env, 0)
drift_data = collect_data(drift_env, 1)

normal_env.close()
drift_env.close()


# BUILD DATASET
df = pd.DataFrame(normal_data + drift_data)

X = []

for _, row in df.iterrows():

    features = (
        row["o_t"]
        + [row["a_t"]]
        + row["delta_o"]
        + [row["reward"]]
    )

    X.append(features)

X = np.array(X)

y = df["label"].values


# TRAIN / TEST

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = SVC(kernel="rbf")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nMountainCar Accuracy:")
print(accuracy)