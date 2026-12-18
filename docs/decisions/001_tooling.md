# 001: Use uv, pytest and ruff

## Decision
Manage Python, dependencies and environments with uv. Test with pytest. Lint and format with ruff.

## Alternatives considered
pip + venv, Poetry; flake8 + black.

## Why
One fast tool for Python versions and locked dependencies, so CI and my laptop install the same thing.
ruff replaces two tools and runs in milliseconds.