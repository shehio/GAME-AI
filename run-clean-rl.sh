#!/bin/bash
set -e
cd "$(dirname "$0")"

command -v poetry > /dev/null || brew install poetry
[ -d cleanrl/.git ] || git clone https://github.com/vwxyzjn/cleanrl.git

cd cleanrl
poetry install -E atari
poetry run tensorboard --logdir runs &
poetry run python cleanrl/dqn_atari.py --env-id BreakoutNoFrameskip-v4
