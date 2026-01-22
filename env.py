
# env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from simulator import HydroSimulator  # <-- ADD THIS LINE

class HydroponicsEnv(gym.Env):
    metadata = {'render_modes': []}
    
    def __init__(self):
        super().__init__()
        self.sim = HydroSimulator()
        
        # Actions: [nutrient_dose, water_dose, ph_dose, fan, heater]
        self.action_space = spaces.Box(
            low=np.array([0, 0, -1, 0, 0], dtype=np.float32), 
            high=np.array([1, 1, 1, 1, 1], dtype=np.float32), 
            dtype=np.float32
        )
        
        # Observations: [temp, hum, co2, res_temp, ec, ph, time_sin, time_cos, plant_age, biomass_norm]
        self.observation_space = spaces.Box(
            low=np.array([5, 10, 300, 5, 0.0, 0.0, -1, -1, 0, 0], dtype=np.float32),
            high=np.array([45, 100, 2000, 35, 5.0, 14.0, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
        state = self.sim.reset()
        return state.astype(np.float32), {}
    
    def step(self, action):
        old_biomass = self.sim.biomass
        next_state = self.sim.step(action).astype(np.float32)
        
        # Extract state variables
        temp = next_state[0]
        ec = next_state[4]
        ph = next_state[5]
        age = next_state[8]
        biomass_norm = next_state[9]
        
        # Dynamic EC target based on plant age
        ec_target = 1.2 + 1.0 * age
        
        # Reward components
        ph_penalty = -2.0 * abs(ph - 6.0)
        ec_penalty = -1.0 * abs(ec - ec_target)
        temp_penalty = -0.1 * abs(temp - 24.0)
        
        reward = ph_penalty + ec_penalty + temp_penalty
        
        # Bonuses for ideal conditions
        if 5.8 <= ph <= 6.2:
            reward += 1.0
        if abs(ec - ec_target) < 0.2:
            reward += 0.5
        if 22 <= temp <= 26:
            reward += 0.3
            
        # Growth reward (scaled)
        growth_reward = (self.sim.biomass - old_biomass) * 100.0
        reward += growth_reward
        
        # Small penalty for excessive actions (encourage efficiency)
        action_penalty = -0.01 * np.sum(np.abs(action))
        reward += action_penalty
        
        # Termination conditions
        terminated = (ph < 4.0 or ph > 9.0 or 
                     temp < 15 or temp > 35 or
                     ec < 0.1 or ec > 4.0)
        
        # Episode length limit (7 days = 2016 time steps)
        truncated = self.sim.time_step >= 2016
        
        # Penalty for early termination
        if terminated:
            reward -= 50.0
        
        return next_state, float(reward), terminated, truncated, {}

