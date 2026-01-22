# train_with_tensorboard.py
"""
Training script with TensorBoard logging enabled.
Uses the separate tensorboard_callback.py module.

To train WITHOUT TensorBoard, just use the original train.py instead.
"""

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
import os
from env import HydroponicsEnv

# Import the TensorBoard callback (comment this out to disable)
from tensorboard_callback import DetailedTensorboardCallback


def make_env():
    """Create and wrap the environment"""
    env = HydroponicsEnv()
    env = Monitor(env)
    return env


if __name__ == "__main__":
    print("="*70)
    print("HYDROPONICS RL TRAINING WITH TENSORBOARD")
    print("="*70)
    
    # Create directories
    os.makedirs("./logs", exist_ok=True)
    os.makedirs("./models", exist_ok=True)
    
    log_dir = "./logs/tensorboard"
    
    # Create environments
    env = DummyVecEnv([make_env])
    eval_env = DummyVecEnv([make_env])
    
    # ============================================================
    # TENSORBOARD CALLBACK - Comment out these 2 lines to disable
    # ============================================================
    tensorboard_callback = DetailedTensorboardCallback(
        log_dir=log_dir, 
        verbose=1  # Set to 0 for silent, 2 for debug
    )
    
    # Other callbacks (evaluation and checkpoints)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/best_model",
        log_path="./logs/eval",
        eval_freq=10000,
        deterministic=True,
        render=False,
        verbose=1
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path="./models/checkpoints",
        name_prefix="hydro_ppo",
        verbose=1
    )
    
    # Create PPO model
    print("\nInitializing PPO model...")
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
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=log_dir  # Built-in SB3 logging
    )
    
    total_timesteps = 500_000
    
    print("\n" + "="*70)
    print(f"Starting training for {total_timesteps:,} timesteps")
    print("="*70)
    print("\n📊 TensorBoard Visualization:")
    print("  1. Open a new terminal")
    print(f"  2. Run: tensorboard --logdir {log_dir}")
    print("  3. Open browser: http://localhost:6006")
    print("\n" + "="*70 + "\n")
    
    # Train the model
    # ============================================================
    # To disable TensorBoard: remove tensorboard_callback from the list
    # ============================================================
    model.learn(
        total_timesteps=total_timesteps,
        callback=[
            tensorboard_callback,  # <-- Comment this line to disable custom logging
            eval_callback, 
            checkpoint_callback
        ],
        progress_bar=True
    )
    
    # Save final model
    model.save("./models/hydro_ppo_final")
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    print(f"\n📁 Models saved:")
    print(f"  • Final: ./models/hydro_ppo_final.zip")
    print(f"  • Best: ./models/best_model/best_model.zip")
    print(f"  • Checkpoints: ./models/checkpoints/")
    print(f"\n📊 TensorBoard logs: {log_dir}")
    print("\n💡 View results:")
    print(f"  tensorboard --logdir {log_dir}")
    print("="*70 + "\n")
