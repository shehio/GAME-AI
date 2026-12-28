from ale_py import ALEInterface
from ale_py.roms import Breakout
import matplotlib.pyplot as plt

ale = ALEInterface()
ale.loadROM(Breakout)
ale.reset_game()

reward = ale.act(0)  # noop
screen_obs = ale.getScreenRGB()

plt.imshow(screen_obs)
plt.show()