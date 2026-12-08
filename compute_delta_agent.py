import pandas as pd
import numpy as np

def compute_delta(input_file, output_file):
    df = pd.read_csv(input_file)

    # convert string to list
    df["o_t"] = df["o_t"].apply(eval)
    df["o_t1"] = df["o_t1"].apply(eval)

    delta_list = []

    for i in range(len(df)):
        o_t = np.array(df.loc[i, "o_t"])
        o_t1 = np.array(df.loc[i, "o_t1"])

        delta = o_t1 - o_t
        delta_list.append(delta.tolist())

    df["delta_o"] = delta_list

    df.to_csv(output_file, index=False)
    print(f"Saved: {output_file}")


# NORMAL DATA
compute_delta(
    "data/agent_transitions.csv",
    "data/agent_transitions_with_delta.csv"
)

# DRIFT DATA
compute_delta(
    "data/drift_transitions.csv",
    "data/drift_transitions_with_delta.csv"
)