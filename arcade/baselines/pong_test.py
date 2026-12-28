from stable_baselines3 import DQN
from helpers import create_atari_environment, render_model

env_name = 'PongNoFrameskip-v4'
env = create_atari_environment(name=env_name, render=True, frame_stack=4)
model = DQN.load('final_dqn_pong.zip')
render_model(env, model, 10 * 1000)
