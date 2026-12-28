# Game AI
This is a repository for studying AI in games. It investigates classical search methods, such as graph-based and tree-based methods, classical Reinforcement Learning methods with tabular Q-function, and more modern approaches relying on a policy network and temporal difference. The plan is to significantly expand this repository, covering more challenging game states and action spaces and focusing on sample efficiency and computational resources, offering exciting possibilities for AI in gaming. We start with having the two top chess engines play against each other.

## Repo's Objectives
1. Learn about the theory behind AI in games and the taxanomy of algorithms
2. Run pre-built models
3. Learn about training such models using different algorithms

## What's Implemented
| Directory | What's inside |
|-----------|---------------|
| [`chess/`](chess) | Stockfish and Leela Chess Zero (lc0) integration: build scripts for both engines, a UCI client for lc0, engine-vs-engine matches (`stockfish_vs_leela.py`), and move-by-move analysis of famous games (`game-analysis.py`). See [chess/README.md](chess/README.md). |
| [`arcade/`](arcade) | Atari gameplay via the Arcade Learning Environment and Gymnasium (`main.py`, `ale_gym.py`), plus Stable-Baselines3 training/evaluation scripts for Breakout (PPO), Pong (DQN), and LunarLander (PPO) under `arcade/baselines/`. |
| [`graph-search/`](graph-search) | Classical graph search: BFS solution to the jealous-husbands river-crossing puzzle. |
| `cleanrl/` | [CleanRL](https://github.com/vwxyzjn/cleanrl), cloned and driven by `run-clean-rl.sh` (e.g. DQN on Breakout). |

## How to Run
```bash
./init.sh                                  # create venv, install requirements, download Atari ROMs
python arcade/ale_gym.py                   # random policy on Breakout with rendering
cd arcade/baselines && python breakout_train.py   # train PPO on Breakout
```
For the chess engines, follow [chess/README.md](chess/README.md). For CleanRL, run `bash run-clean-rl.sh`, which clones it on the first run. LunarLander also needs `brew install swig`, then `pip install "gymnasium[box2d]==0.29.1"`.

## Why?
- AI benchmarking
- Challenge Human Players
- Simulation-Based Testing: Test if the game is playable.
- NPC Creation: Avoid highly efficient, yet predictable and boring play style. Acadamics have argued for Turing test for NPCs.

## Games Classification
Games can be classified into many different dimensions based on
 - Observability
 - Stochasticity
 - Time Granularity
 
<img width="458" alt="Games I" src="https://github.com/user-attachments/assets/6d388b66-1e0b-4657-9d17-e4603e21968a">

## Gameplay Algorithms
There are three main ways for gameplay: Planning-based approaches, Reinforcement Learning (RL), and Surpervised Learning. Most agents employ one or a composite of these approaches.

Planning approaches include tree-search (both classical and stochastic), evolutionary planning, and symbolic representation. RL algorithms can have different categorization based on employing a model and optimizing a value function or a policy. The most successful RL algorithms in game-play are generally model-free policy-based although they're sample inefficient and unstable. Supervised learning algorithms include behavioral cloning, which is learning actions from experienced players.

The choice of an algorithm or a category of algorithms usually rely on
- [Game's Nature](#Games-Classification)
- Action Space: Branching factor and Game State Representation
- Time an agent has before making a decision
- Presence of source code

### Branching Factor
```mermaid
xychart-beta
    title "Chess"
    x-axis "turn" [1, 10, 20, 30, 40, 50, 60, 70]
    y-axis "Branching Factor" 1 --> 50
    line [20, 20, 35,  35, 35, 35, 15, 15]
```
This graph is based on averages I found online. A better estimate is to analyze most famous games in the pgn format and get more concrete averages or simulate games between computer players and see the number of valid moves at every turn so the graph is more realistic. The branching factor of chess dwarfs when compared to Go!

| Game       | Average Branching Factor |
|------------|-----------------------------
| Chess      | 33                       |
| Go         | 250                      |
| Pac-Man    | 4                        |
| Checkers   | 8                        |

Searching a game tree of depth `d` and branching factor `b` is $O(b^d)$.

### Action Space
The bigger the action space, the longer it takes for a policy (approximated using a neural network) to stabilize. To counter the time requirement and sample inefficiency, `macro-actions` and different/sampled `game-state representation` could be used.

### Game State Represenatation and Source Code
Sometimes, the source code is present so an API exists (or could exist) to provide a richer state reprentation while other times, when source code is not present, raw pixels are used for example.

### More Considerations
- Training Time
- Transferability of the trained policy from one game to another

### Classical/Stochastic Tree Search
Usually applied to games that feature full observability.

### Evolutionary Planning
A plan is a sequence on which mutation and crossover are applied.

### Reinforcement Learning (Classical, Deep, Evolutionary)
Applicable to games when there's sufficient learning time. Since Q-values (state, action) couldn't be stored for billions of states for video games, academics used funcion approximators, thus neural networks were introduced.

#### Catastrophic Forgetting
Catastrophic forgetting, also known as catastrophic interference, is a phenomenon observed in artificial neural networks where the model abruptly and drastically forgets previously learned information upon learning new information.

#### Experience Replay
Experience replay is a technique used to mitigate the problem of catastrophic forgetting in reinforcement learning. It involves storing the agent's past experiences in a replay buffer and then randomly sampling from this buffer to train the model.


### Suprevised Learning
Function approximators that behave like a skilled player.

### Comparison

| Algorithm Family       | Pros | Cons |
|------------------------|------|------|
| Tree Search            |   Strong for games that require adversarial planning. | Sometimes can be very expensive to go deeper depending on branching factor. Also, don't work well for hidden information games. |
| Evolutionary Planning  |      |      |
| RL                     | Strong with games that require perception, motor skills, and continuous movement. | Game state representation dictates how cheap or expensive training and evaluation is. Also, subject to the pifalls of function approximators. |
| Supervised Learning    |      |      |

### Classical Games
- Atari 2600
- Nintendo NES
- Commodore 64
- ZX Spectrum


### Video Game Gameplay Conception
- [Arcade Learning Environment](https://github.com/Farama-Foundation/Arcade-Learning-Environment)
- [Microsoft vs Ms. Pac-Man](https://blogs.microsoft.com/ai/divide-conquer-microsoft-researchers-used-ai-master-ms-pac-man/)
- [Berkeley's Pac-Man Projects](http://ai.berkeley.edu/project_overview)


### Regret and Card Games
Card games feature hidden information. When playing poker and similar games, Counterfactual Regret Minimization algorithms are used. Agents learn by self-play similar to how RL learns by playing checkers and backgammon. Regret is the difference between the action that was taken and the action that could have been taken.

```python
def get_action(self):
    strategy = self.get_strategy()
    return np.random.choice(self.num_actions, p=strategy)
def train(self):
    for _ in range(self.num_iterations):
        action = self.get_action()
        payoff = np.random.rand()  # Simulating the payoff randomly
        self.update_regret(action, payoff)
```

### Game Classification
- Board Games
- Card Games
- Classic Arcade Games
- Strategy Games
- Racing Games
- First Person Games
- Interactive Games

## Experiment Tracking and Cloud Runs

### What Is Instrumented
The SB3 training loop in `arcade/baselines/helpers.py` (`train()`) reports to [Weights and Biases](https://wandb.ai) (entity `shehio`, project `game-ai`): `wandb.init` runs with `sync_tensorboard=True`, so every scalar SB3 already writes to tensorboard (`rollout/ep_rew_mean`, `rollout/ep_len_mean`, `train/*`, `time/fps`) is forwarded, and a `WandbCallback` uploads the model topology. Each epoch of the loop also logs `epoch` and `elapsed_minutes`, and the total wall time lands in the run summary. All hyperparameters (algorithm, environment, policy, timesteps, epochs, seed, and the algorithm-specific parameters) are captured in the run config. `breakout_train.py`, `pong_train.py`, and `train_baselines.py` inherit this for free. `arcade/baselines/train_agent.py` is a CLI wrapper around the same loop (choose PPO or DQN, environment, budget, DQN replay-buffer size and exploration fraction) and additionally logs a post-training evaluation as summary metrics (`eval/mean_reward`, `eval/std_reward`).

### Running With and Without wandb
```bash
export WANDB_API_KEY=<your key>   # or `wandb login` once
python arcade/baselines/train_agent.py --algo PPO --env Breakout-v4 --timesteps 100000 --epochs 5
```
Without wandb (offline machines, quick experiments), pass `--no-wandb` to any training script or set `WANDB_MODE=disabled`; training proceeds unchanged with tensorboard logs only. If the `wandb` package is missing or `wandb.init` fails, training also continues untracked.

On the pinned local stack, `AutoROM --accept-license` (see `init.sh`) drops the Atari ROMs into the `AutoROM` package rather than where `ale-py` looks for them, so the Atari environments need one extra step before any of the above will run:
```bash
ale-import-roms "$(python -c 'import AutoROM, os; print(os.path.join(os.path.dirname(AutoROM.__file__), "roms"))')"
```

### A Two-Variant Comparison
The quickest way to see two runs overlay is to train PPO and DQN with the same environment, budget, and seed, and tag both:
```bash
python arcade/baselines/train_agent.py --algo PPO --env PongNoFrameskip-v4 --timesteps 5000 --epochs 5 \
    --seed 0 --buffer-size 25000 --eval-episodes 2 --torch-threads 2 --tag smoke-ab
python arcade/baselines/train_agent.py --algo DQN --env PongNoFrameskip-v4 --timesteps 5000 --epochs 5 \
    --seed 0 --buffer-size 25000 --eval-episodes 2 --torch-threads 2 --tag smoke-ab
```
Filter the project by the `smoke-ab` tag and the two `rollout/ep_rew_mean` curves plot on the same axes.

### Hyperparameter Sweeps
Two sweep configs live in `sweeps/`:
- `sweeps/ppo_vs_dqn.yaml`: PPO vs DQN on Breakout with the same timestep budget, across three seeds.
- `sweeps/dqn_pong_replay.yaml`: Bayesian search over DQN replay-buffer size and exploration fraction on Pong.

```bash
wandb sweep sweeps/ppo_vs_dqn.yaml   # prints a sweep id
wandb agent shehio/game-ai/<sweep-id>
```

### Running on Modal
`modal_app.py` runs the same training on a Modal A10G GPU. One-time setup:
```bash
pip install modal && modal setup
modal secret create wandb WANDB_API_KEY=<your key>
```
Then mirror the local CLI:
```bash
modal run modal_app.py --algo PPO --env ALE/Breakout-v5 --timesteps 1000000 --epochs 10
modal run modal_app.py --algo DQN --env ALE/Pong-v5 --buffer-size 100000
```
The Modal image uses a current SB3 stack whose `ale-py` bundles the Atari ROMs, so use the `ALE/<Game>-v5` environment ids there (locally the pinned `gymnasium==0.29.1` stack keeps the classic `Breakout-v4` style ids).

## Glossary
- [NPC](https://en.wikipedia.org/wiki/Non-player_character): A non-player character (NPC) is a character in a game that is not controlled by a player. 
- [Game Tree](https://en.wikipedia.org/wiki/Game_tree)
- [Minimax](https://en.wikipedia.org/wiki/Minimax): Assumes no collusion from multiple players for more than two players.
- [Alpha Beta Pruning](https://en.wikipedia.org/wiki/Alpha%E2%80%93beta_pruning)
- [Monte Carlo Tree Search](https://github.com/shehio/monte-carlo-tree-search)
- [Branching Factor](https://en.wikipedia.org/wiki/Branching_factor)

## References
- [Artificial Intelligence and Games](https://gameaibook.org/book.pdf)
