# simulator.py
import numpy as np

class HydroSimulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.temp = 25.0
        self.hum = 60.0
        self.co2 = 800.0
        self.res_temp = 20.0
        self.ec = 1.5
        self.ph = 6.0
        self.time_step = 0
        self.plant_age = 0.0
        self.reservoir_volume = 100.0
        self.max_volume = 110.0
        self.biomass = 0.1  
        return self._state()

    def step(self, action):
        # Action unpacking with clipping to ensure valid ranges
        action = np.clip(action, [0, 0, -1, 0, 0], [1, 1, 1, 1, 1])
        nutrient_dose, water_dose, ph_dose, fan, heater = action

        # 1. Physics: Reservoir Dosing
        NUTRIENT_STOCK_EC = 50.0
        PH_UP_STRENGTH = 0.8
        PH_DOWN_STRENGTH = -1.5
        current_volume = self.reservoir_volume

        # Add water (dilution)
        if water_dose > 0:
            new_vol = current_volume + water_dose
            if new_vol > 0:
                self.ec *= (current_volume / new_vol)
                # Drift toward neutral pH 7.0
                self.ph += (7.0 - self.ph) * 0.05
                self.reservoir_volume = new_vol

        # Add nutrient
        if nutrient_dose > 0:
            if self.reservoir_volume > 0:
                added_ec = (NUTRIENT_STOCK_EC * nutrient_dose) / self.reservoir_volume
                self.ec += added_ec
                self.ph -= 0.05 * nutrient_dose
                self.reservoir_volume += nutrient_dose

        # Add pH adjuster
        if abs(ph_dose) > 0.01:
            ph_change = PH_UP_STRENGTH * max(ph_dose, 0) + PH_DOWN_STRENGTH * min(ph_dose, 0)
            self.ph += ph_change
            self.ec += 0.02 * abs(ph_dose)
            self.reservoir_volume += abs(ph_dose) * 0.1

        # 2. Environmental Dynamics
        if self.reservoir_volume > self.max_volume:
            self.ec *= (self.max_volume / self.reservoir_volume)
            self.reservoir_volume = self.max_volume

        evaporation = 0.05
        if self.reservoir_volume > evaporation:
            vol_before = self.reservoir_volume
            self.reservoir_volume -= evaporation
            if self.reservoir_volume > 0:
                self.ec *= (vol_before / self.reservoir_volume)

        # 3. Growth Model
        hour = (self.time_step * 5 / 60) % 24
        light = max(0, np.sin(2 * np.pi * hour / 24))
        co2_factor = np.clip(self.co2 / 800.0, 0, 1.5)
        hum_factor = np.clip((self.hum - 50) / 25, 0, 1)
        
        ph_factor = np.exp(-((self.ph - 6.0)**2 / (2 * 0.5**2)))
        ec_target = 1.2 + 1.0 * self.plant_age
        ec_factor = np.exp(-((self.ec - ec_target)**2 / (2 * 0.5**2)))
        temp_factor = np.exp(-((self.temp - 24.0)**2 / (2 * 4.0**2)))

        max_biomass = 10.0
        base_r = 0.2
        dt = 5 / 1440.0
        growth_factors = light * co2_factor * hum_factor * ph_factor * ec_factor * temp_factor
        
        growth_rate = base_r * self.biomass * (1 - self.biomass / max_biomass) * growth_factors
        growth_rate = max(0, growth_rate)
        
        self.biomass += growth_rate * dt
        self.biomass = np.clip(self.biomass, 0.01, max_biomass)

        # 4. Resource & Air Dynamics
        base_cons = 0.012
        ec_consumption = base_cons * (growth_rate / (base_r + 1e-6))
        self.ec -= ec_consumption

        # Natural pH drift
        self.ph += np.random.normal(0.002, 0.003) 
        
        # Temperature dynamics
        net_heat = 0.02 - 0.15 * fan + 0.20 * heater 
        self.temp += net_heat + np.random.normal(0, 0.05)
        
        # Humidity and CO2
        self.hum += (0.2 - 0.4 * fan) + np.random.normal(0, 0.1)
        self.co2 -= (15 * fan) + np.random.normal(0, 2)

        # 5. Time & Clamps
        self.time_step += 1
        self.plant_age = min(self.plant_age + 5 / 1440.0, 1.0) 

        self.ec = np.clip(self.ec, 0.0, 5.0)
        self.ph = np.clip(self.ph, 0.0, 14.0)
        self.temp = np.clip(self.temp, 5.0, 45.0)
        self.hum = np.clip(self.hum, 10.0, 100.0)
        self.co2 = np.clip(self.co2, 300.0, 2000.0)
        self.reservoir_volume = np.clip(self.reservoir_volume, 0.0, self.max_volume)

        return self._state()

    def _state(self):
        hour = (self.time_step * 5 / 60) % 24
        time_sin = np.sin(2 * np.pi * hour / 24)
        time_cos = np.cos(2 * np.pi * hour / 24)
        norm_biomass = self.biomass / 10.0

        return np.array([
            self.temp, self.hum, self.co2, self.res_temp,
            self.ec, self.ph, time_sin, time_cos,
            self.plant_age, norm_biomass
        ], dtype=np.float32)

