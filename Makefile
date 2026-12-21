.PHONY: sample test check

sample:
	python examples/run_sample_analysis.py

test:
	pytest

check:
	ruff check src tests examples tools
	python tools/check_release.py
	pytest
