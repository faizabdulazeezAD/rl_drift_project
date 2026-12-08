import pandas as pd
import numpy as np
import random

df = pd.read_csv("data/agent_transitions.csv")

# convert strings to lists
df["o_t1"] = df["o_t1"].apply(eval)

drifted_states = []

for i in range(len(df) - 1):

    # next state
    o_t1 = np.array(df.loc[i, "o_t1"])

    # following tHEnext state
    o_t2 = np.array(df.loc[i + 1, "o_t1"])

    # small drift amount
    lam = random.uniform(0.02, 0.05)

    # small gaussian noise
    noise = np.random.normal(0, 0.005, size=len(o_t1))

    # corrected drift generation
    drifted = (1 - lam) * o_t1 + lam * o_t2 + noise

    drifted_states.append(drifted.tolist())

# i am using this to remove last row to match lengths
df = df.iloc[:-1]

df["o_t1_drift"] = drifted_states

df.to_csv("data/corrected_drift.csv", index=False)

print("Corrected synthetic drift generated.")