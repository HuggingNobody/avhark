#!/usr/bin/env bash
# 本地一键跑全部检查
set -euo pipefail
ruff check .
ruff format --check .
mypy
pytest --cov=avhark
