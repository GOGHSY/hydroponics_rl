# train.py
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os
from env import HydroponicsEnv  # <-- This line was missing!

def make_env():
    """Create and wrap the environment"""
    env = HydroponicsEnv()
    env = Monitor(env)
    return env

if __name__ == "__main__":
    # Create directories for saving
    os.makedirs("./logs", exist_ok=True)
    os.makedirs("./models", exist_ok=True)
    
    # Create environment
    env = DummyVecEnv([make_env])
    
    # Create eval environment
    eval_env = DummyVecEnv([make_env])
    
    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/best_model",
        log_path="./logs/eval",
        eval_freq=10000,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path="./models/checkpoints",
        name_prefix="hydro_ppo"
    )
    
    # Create PPO model with improved hyperparameters
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # Encourage exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log="./logs/tensorboard"
    )
    
    # Train the model
    total_timesteps = 500_000
    print(f"Starting training for {total_timesteps} timesteps...")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback]
    )
    
    # Save final model
    model.save("./models/hydro_ppo_final")
    print("Training finished! Model saved as 'hydro_ppo_final'.")
    print("Best model saved in ./models/best_model/")
