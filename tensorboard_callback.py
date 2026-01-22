# tensorboard_callback.py
"""
Custom TensorBoard callback for detailed hydroponics monitoring.
This is a standalone file that can be easily added or removed.

Usage:
    from tensorboard_callback import DetailedTensorboardCallback
    callback = DetailedTensorboardCallback(log_dir="./logs/tensorboard")
"""

from stable_baselines3.common.callbacks import BaseCallback
from torch.utils.tensorboard import SummaryWriter
import numpy as np


class DetailedTensorboardCallback(BaseCallback):
    """
    Custom callback for logging detailed metrics to TensorBoard.
    Tracks environmental conditions, control performance, and learning progress.
    """
    
    def __init__(self, log_dir, verbose=0):
        """
        Args:
            log_dir: Directory to save TensorBoard logs
            verbose: Verbosity level (0=silent, 1=info, 2=debug)
        """
        super().__init__(verbose)
        self.log_dir = log_dir
        self.writer = None
        
        # Episode tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_ec = []
        self.episode_ph = []
        self.episode_temp = []
        self.episode_biomass = []
        self.episode_actions = [[] for _ in range(5)]  # 5 actions
        
        # Performance metrics
        self.ph_in_range_count = 0
        self.temp_in_range_count = 0
        self.ec_deviation_sum = 0
        self.step_count = 0
        
    def _init_callback(self) -> None:
        """Initialize TensorBoard writer"""
        if self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir)
            if self.verbose >= 1:
                print(f"TensorBoard logging to: {self.log_dir}")
            
    def _on_step(self) -> bool:
        """Called at every step of training"""
        
        # Log episode completion metrics
        if len(self.locals.get('infos', [])) > 0:
            for idx, info in enumerate(self.locals['infos']):
                if 'episode' in info:
                    # Episode just finished
                    ep_info = info['episode']
                    episode_num = len(self.episode_rewards)
                    
                    # Log basic episode metrics
                    self.writer.add_scalar('Episode/Reward', ep_info['r'], episode_num)
                    self.writer.add_scalar('Episode/Length', ep_info['l'], episode_num)
                    
                    # Success = completing full episode (2016 steps = 7 days)
                    success = 1 if ep_info['l'] >= 2000 else 0
                    self.writer.add_scalar('Episode/Success_Rate', success, episode_num)
                    
                    if self.verbose >= 2:
                        print(f"Episode {episode_num}: Reward={ep_info['r']:.1f}, Length={ep_info['l']}, Success={success}")
        
        # Track every step's detailed metrics
        if hasattr(self.locals.get('new_obs'), '__len__'):
            for idx in range(len(self.locals['new_obs'])):
                obs = self.locals['new_obs'][idx]
                action = self.locals['actions'][idx]
                reward = self.locals['rewards'][idx]
                
                # Extract state variables from observation
                # obs = [temp, hum, co2, res_temp, ec, ph, time_sin, time_cos, plant_age, biomass_norm]
                temp = obs[0]
                hum = obs[1]
                co2 = obs[2]
                ec = obs[4]
                ph = obs[5]
                plant_age = obs[8]
                biomass = obs[9] * 10.0  # Denormalize (0-1 -> 0-10 kg)
                
                # Track metrics for later averaging
                self.episode_rewards.append(reward)
                self.episode_ec.append(ec)
                self.episode_ph.append(ph)
                self.episode_temp.append(temp)
                self.episode_biomass.append(biomass)
                
                # Track each action dimension
                for i in range(5):
                    self.episode_actions[i].append(action[i])
                
                # Calculate performance metrics
                ec_target = 1.2 + 1.0 * plant_age  # Dynamic EC target
                ec_deviation = abs(ec - ec_target)
                self.ec_deviation_sum += ec_deviation
                
                # Count steps in optimal range
                if 5.8 <= ph <= 6.2:
                    self.ph_in_range_count += 1
                if 22 <= temp <= 26:
                    self.temp_in_range_count += 1
                    
                self.step_count += 1
                
                # Log detailed metrics every 100 steps (to avoid overwhelming TensorBoard)
                if self.step_count % 100 == 0:
                    global_step = self.num_timesteps
                    
                    # === ENVIRONMENT STATE ===
                    self.writer.add_scalar('Environment/Temperature', temp, global_step)
                    self.writer.add_scalar('Environment/Humidity', hum, global_step)
                    self.writer.add_scalar('Environment/CO2', co2, global_step)
                    self.writer.add_scalar('Environment/EC', ec, global_step)
                    self.writer.add_scalar('Environment/pH', ph, global_step)
                    self.writer.add_scalar('Environment/Biomass', biomass, global_step)
                    self.writer.add_scalar('Environment/Plant_Age', plant_age, global_step)
                    
                    # === CONTROL TARGETS VS ACTUAL ===
                    self.writer.add_scalar('Control/EC_Target', ec_target, global_step)
                    self.writer.add_scalar('Control/EC_Deviation', ec_deviation, global_step)
                    self.writer.add_scalar('Control/pH_Deviation', abs(ph - 6.0), global_step)
                    self.writer.add_scalar('Control/Temp_Deviation', abs(temp - 24.0), global_step)
                    
                    # === ACTIONS ===
                    action_names = ['Nutrient_Dose', 'Water_Dose', 'pH_Dose', 'Fan', 'Heater']
                    for i, name in enumerate(action_names):
                        self.writer.add_scalar(f'Actions/{name}', action[i], global_step)
                    
                    # === PERFORMANCE METRICS ===
                    if self.step_count > 0:
                        ph_accuracy = (self.ph_in_range_count / self.step_count) * 100
                        temp_accuracy = (self.temp_in_range_count / self.step_count) * 100
                        avg_ec_dev = self.ec_deviation_sum / self.step_count
                        
                        self.writer.add_scalar('Performance/pH_Accuracy_%', ph_accuracy, global_step)
                        self.writer.add_scalar('Performance/Temp_Accuracy_%', temp_accuracy, global_step)
                        self.writer.add_scalar('Performance/Avg_EC_Deviation', avg_ec_dev, global_step)
                        
                        # Overall control score (0-100)
                        control_score = (ph_accuracy + temp_accuracy) / 2 - (avg_ec_dev * 10)
                        self.writer.add_scalar('Performance/Overall_Control_Score', control_score, global_step)
                
                # Log histograms every 1000 steps
                if self.step_count % 1000 == 0 and len(self.episode_ph) > 0:
                    global_step = self.num_timesteps
                    
                    # Get last 1000 data points for distributions
                    recent_ph = np.array(self.episode_ph[-1000:])
                    recent_ec = np.array(self.episode_ec[-1000:])
                    recent_temp = np.array(self.episode_temp[-1000:])
                    recent_biomass = np.array(self.episode_biomass[-1000:])
                    
                    # Log distributions
                    self.writer.add_histogram('Distributions/pH', recent_ph, global_step)
                    self.writer.add_histogram('Distributions/EC', recent_ec, global_step)
                    self.writer.add_histogram('Distributions/Temperature', recent_temp, global_step)
                    self.writer.add_histogram('Distributions/Biomass', recent_biomass, global_step)
                    
                    # Log action distributions
                    for i, name in enumerate(['Nutrient', 'Water', 'pH_Adj', 'Fan', 'Heater']):
                        recent_actions = np.array(self.episode_actions[i][-1000:])
                        self.writer.add_histogram(f'Action_Distributions/{name}', recent_actions, global_step)
        
        return True
    
    def _on_training_end(self) -> None:
        """Called at the end of training"""
        if self.writer:
            # Log final statistics
            if self.step_count > 0:
                final_ph_accuracy = (self.ph_in_range_count / self.step_count) * 100
                final_temp_accuracy = (self.temp_in_range_count / self.step_count) * 100
                final_ec_deviation = self.ec_deviation_sum / self.step_count
                
                print("\n" + "="*60)
                print("FINAL PERFORMANCE SUMMARY")
                print("="*60)
                print(f"pH Accuracy: {final_ph_accuracy:.1f}%")
                print(f"Temperature Accuracy: {final_temp_accuracy:.1f}%")
                print(f"Average EC Deviation: {final_ec_deviation:.3f}")
                print("="*60 + "\n")
            
            self.writer.close()
            if self.verbose >= 1:
                print(f"TensorBoard logs saved to: {self.log_dir}")


# Convenience function for easy import
def create_tensorboard_callback(log_dir="./logs/tensorboard", verbose=1):
    """
    Create and return a DetailedTensorboardCallback instance.
    
    Args:
        log_dir: Directory for TensorBoard logs
        verbose: Verbosity level
        
    Returns:
        DetailedTensorboardCallback instance
    """
    return DetailedTensorboardCallback(log_dir=log_dir, verbose=verbose)
