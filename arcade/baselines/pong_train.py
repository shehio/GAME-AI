from helpers import create_directory_if_not_exists, create_atari_environment, train
from stable_baselines3 import DQN

env_name = 'PongNoFrameskip-v4'  # AtariWrapper already skips 4 frames
log_directory = 'logs'
model_directory = f'models/DQN/{env_name}'

env = create_atari_environment(env_name, render=False, frame_stack=4)
create_directory_if_not_exists(model_directory)
create_directory_if_not_exists(log_directory)

# Use 'CnnPolicy' for image-based observations like Atari Breakout
# The default 1M replay buffer needs far more memory than a laptop has. This one takes about 3 GB.
model = DQN('CnnPolicy', env, verbose=1, tensorboard_log=log_directory,
            buffer_size=100_000, optimize_memory_usage=True,
            replay_buffer_kwargs={'handle_timeout_termination': False})

timesteps = 10000
epochs = 1000
model = train(model, timesteps, epochs, env_name, model_directory)
model.save('final_dqn_pong')

