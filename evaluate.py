import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import PPO
from env import HydroponicsEnv

model = PPO.load("hydro_ppo_v3_stable")
env = HydroponicsEnv()
obs, _ = env.reset()

history = []
for _ in range(2016):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action)
    history.append(obs)
    if terminated or truncated:
        break

df = pd.DataFrame(history, columns=['temp', 'hum', 'co2', 'res_temp', 'ec', 'ph', 'sin', 'cos', 'age', 'biomass'])
df.to_csv("eval_results.csv")
print("Evaluation complete. Data saved to eval_results.csv")