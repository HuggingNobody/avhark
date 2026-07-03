.PHONY: install dev lint format type test cov examples clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

lint:
	ruff check .

format:
	ruff format .

type:
	mypy

test:
	pytest -q

cov:
	pytest --cov=avhark --cov-report=term-missing

examples:
	python examples/av_asr_demo.py
	python examples/diarization_demo.py
	python examples/event_tagging_demo.py

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
