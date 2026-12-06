.PHONY: install test bundle notebook clean

install:            ## editable install with test dependencies
	pip install -e ".[dev]"

test:               ## unit tests + bundle / notebook integrity checks
	python -m pytest

bundle:             ## rebuild notebooks/.../bundle from local pipeline outputs (needs tmp/dec6_cache)
	python scripts/build_notebook_bundle.py

notebook:           ## re-execute and save the notebook from the bundle (~40 s)
	python scripts/build_notebook.py

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf .pytest_cache build dist src/*.egg-info
