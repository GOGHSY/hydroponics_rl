# Create test_model.py
cat > test_model.py << 'EOFILE'
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from env import HydroponicsEnv

# Configuration
NUM_RUNS = 10
MODEL_PATH = "models/hydro_ppo_final"

print("="*60)
print(f"Testing Trained Hydroponics Controller")
print("="*60)
print(f"Model: {MODEL_PATH}")
print(f"Number of test episodes: {NUM_RUNS}")
print("="*60)

# Load environment and model
env = HydroponicsEnv()
try:
    model = PPO.load(MODEL_PATH)
    print("✓ Model loaded successfully")
except FileNotFoundError:
    print(f"✗ Model not found at {MODEL_PATH}")
    print("Available models:")
    print("  - models/hydro_ppo_final.zip")
    print("  - models/best_model/best_model.zip")
    exit(1)

# Storage for metrics
all_rewards = []
all_ec = []
all_ph = []
all_temp = []
all_biomass = []

print("\nRunning simulations...")

for episode in range(NUM_RUNS):
    obs, _ = env.reset()
    
    ep_reward = []
    ep_ec = []
    ep_ph = []
    ep_temp = []
    ep_biomass = []
    
    done = truncated = False
    step = 0
    
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        
        ep_reward.append(reward)
        ep_ec.append(obs[4])
        ep_ph.append(obs[5])
        ep_temp.append(obs[0])
        ep_biomass.append(obs[9] * 10.0)
        
        step += 1
    
    all_rewards.append(ep_reward)
    all_ec.append(ep_ec)
    all_ph.append(ep_ph)
    all_temp.append(ep_temp)
    all_biomass.append(ep_biomass)
    
    total_reward = sum(ep_reward)
    final_biomass = ep_biomass[-1]
    
    print(f"Episode {episode+1}/{NUM_RUNS}: Steps={step}, Reward={total_reward:.1f}, "
          f"Biomass={final_biomass:.2f}kg, Terminated={'Yes' if done else 'No'}")

print("\n" + "="*60)
print("Generating plots...")

# Padding
max_len = max(len(ep) for ep in all_rewards)
def pad_and_stack(sequences, length):
    return np.array([np.pad(s, (0, length - len(s)), mode='edge') for s in sequences])

all_rewards_arr = pad_and_stack(all_rewards, max_len)
all_ec_arr = pad_and_stack(all_ec, max_len)
all_ph_arr = pad_and_stack(all_ph, max_len)
all_temp_arr = pad_and_stack(all_temp, max_len)
all_biomass_arr = pad_and_stack(all_biomass, max_len)

timesteps = np.arange(max_len)
hours = timesteps * 5 / 60

mean_reward = np.mean(all_rewards_arr, axis=0)
std_reward = np.std(all_rewards_arr, axis=0)
mean_ec = np.mean(all_ec_arr, axis=0)
mean_ph = np.mean(all_ph_arr, axis=0)
mean_temp = np.mean(all_temp_arr, axis=0)
mean_biomass = np.mean(all_biomass_arr, axis=0)

# Plot
plt.figure(figsize=(14, 10))

plt.subplot(3, 2, 1)
plt.plot(hours, mean_reward, color='purple', label='Mean Reward')
plt.fill_between(hours, mean_reward - std_reward, mean_reward + std_reward,
                 color='purple', alpha=0.2)
plt.title('Reward Over Time')
plt.ylabel('Reward')
plt.legend()
plt.grid(True)

plt.subplot(3, 2, 2)
target_ec = 1.2 + 1.0 * np.linspace(0, 1, max_len)
plt.plot(hours, mean_ec, color='green', label='Actual EC')
plt.plot(hours, target_ec, 'g--', label='Target EC')
plt.title('EC Control')
plt.ylabel('EC (mS/cm)')
plt.legend()
plt.grid(True)

plt.subplot(3, 2, 3)
plt.plot(hours, mean_ph, color='blue', label='Actual pH')
plt.axhline(y=6.0, color='navy', linestyle='--', label='Target (6.0)')
plt.fill_between(hours, 5.8, 6.2, color='blue', alpha=0.1, label='Optimal')
plt.title('pH Control')
plt.ylabel('pH')
plt.legend()
plt.grid(True)

plt.subplot(3, 2, 4)
plt.plot(hours, mean_temp, color='red', label='Actual Temp')
plt.axhline(y=24.0, color='darkred', linestyle='--', label='Target (24°C)')
plt.fill_between(hours, 22, 26, color='red', alpha=0.1, label='Optimal')
plt.title('Temperature Control')
plt.ylabel('Temperature (°C)')
plt.legend()
plt.grid(True)

plt.subplot(3, 2, 5)
plt.plot(hours, mean_biomass, color='forestgreen', linewidth=2)
plt.title('Plant Growth')
plt.ylabel('Biomass (kg)')
plt.xlabel('Time (hours)')
plt.grid(True)

plt.subplot(3, 2, 6)
plt.axis('off')
final_biomass_mean = mean_biomass[-1]
avg_reward = np.mean(mean_reward)
ph_in_range = np.mean((mean_ph >= 5.8) & (mean_ph <= 6.2)) * 100

summary = f"""
PERFORMANCE SUMMARY
{'='*30}

Final Biomass: {final_biomass_mean:.2f} kg
Average Reward: {avg_reward:.1f}

pH in range: {ph_in_range:.1f}%
Episodes: {NUM_RUNS}
Duration: {hours[-1]:.1f} hours
"""
plt.text(0.1, 0.5, summary, transform=plt.gca().transAxes,
         fontsize=11, verticalalignment='center', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.tight_layout()
plt.savefig('hydro_test_results.png', dpi=300)
print("✓ Plot saved as 'hydro_test_results.png'")
plt.show()
EOFILE


