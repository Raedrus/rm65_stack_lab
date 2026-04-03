# Imported Fuwei Stack Environment

This folder contains the user-provided robot, asset, environment, and teleoperation files brought into `rm65_stack_lab` for later cleanup.

## Source Files

- `rl_env.py`
- `rl_env_cfg.py`
- `rl_env_init.py`
- `teleop_RL.py`
- `teleop_rl_env.py`
- `asset/fuwei_description/`
- `asset/box/`
- `asset/Folding_Table.usdz`

## Status

These files were arranged into the project with minimal structural changes only:

- assets were copied into a local `asset/` folder so the existing relative paths keep working
- import lines in `rl_env.py` and `rl_env_init.py` were adjusted to support package-local imports

No task logic, reward logic, teleop behavior, or diffusion-data collection behavior was rewritten yet.

## Notes

- `rl_env.py`, `rl_env_cfg.py`, and `rl_env_init.py` now live together and should be treated as the current imported environment bundle
- `teleop_RL.py` is still a legacy teleop script and will likely need follow-up edits before it is aligned with this package layout or the diffusion dataset format
- `teleop_rl_env.py` is the new simpler teleop entrypoint built on top of `rl_env.py` and intended to be the starting point for later data-collection edits
- the imported asset paths intentionally stay local to this folder to reduce path churn during the next editing phase
