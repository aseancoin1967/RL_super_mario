"""
Test script to verify Super Mario Bros environment setup.
Runs a few steps with random actions and displays the game window.
"""
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT


def main():
    print("[INFO] Initializing Super Mario Bros environment...")
    env = gym_super_mario_bros.make('SuperMarioBros-v0', render_mode='human')
    env = JoypadSpace(env, SIMPLE_MOVEMENT)

    print("[INFO] Resetting environment...")
    obs, info = env.reset()
    print(f"[INFO] Initial observation shape: {obs.shape}")
    print("[INFO] Running 200 test steps with random actions...")

    for step in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    print("[SUCCESS] Environment test completed successfully!")


if __name__ == "__main__":
    main()
