# drivelab

Modular [Gymnasium](https://gymnasium.farama.org/) environment for autonomous vehicle research.

## Installation

**Requirements:** Python 3.10+

```bash
git clone <repo-url>
cd drivelab
pip install -e .
```

To also install development tools (linter, test runner):

```bash
pip install -e ".[dev]"
```

## Quick start

```python
from drivelab import make_env

# Load from the bundled F1Tenth time-trial config (Spa track, Pacejka bicycle model)
env = make_env("configs/f1tenth_time_trial.yaml")

obs, info = env.reset(seed=42)
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

Or construct an environment directly from a map file:

```python
from drivelab import make_env
from drivelab.world.png_yaml_map import PNGYAMLMap

world_map = PNGYAMLMap()
world_map.load("maps/Spa/Spa_map.yaml")
env = make_env("f1tenth", map_path="maps/Spa/Spa_map.yaml")

obs, info = env.reset(seed=0)
```

## Available maps

Track maps live under `maps/` (PNG + YAML pairs in the ROS `map_server` format).
Included circuits: Austin, BrandsHatch, Budapest, Catalunya, Hockenheim, IMS,
Melbourne, MexicoCity, Montreal, Monza, MoscowRaceway, Nuerburgring, Oschersleben,
Sakhir, SaoPaulo, Sepang, Shanghai, Silverstone, Sochi, Spa, Spielberg, YasMarina,
Zandvoort.

## Development

```bash
# Lint
ruff check src/ tests/

# Tests with coverage
pytest --cov=drivelab --cov-report=term-missing
```

CI runs automatically on every push and pull request via GitHub Actions
(`.github/workflows/ci.yml`).
