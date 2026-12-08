

for i in range(len(df)):
    o_t = np.array(df.loc[i, "o_t"])
    o_t1 = np.array(df.loc[i, "o_t1"])

    delta = o_t1 - o_t
    delta_states.append(delta.tolist())

df["delta_o"] = delta_states

df.to_csv("data/transitions_with_delta.csv", index=False)

print("Delta states computed and saved.")