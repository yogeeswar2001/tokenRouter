PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3.11)
CONFIG ?= configs/data.yaml
export PYTHONPATH := src

.PHONY: smoke inspect-data prepare-data test

smoke:
	$(PYTHON) scripts/00_smoke.py --config $(CONFIG)

inspect-data:
	$(PYTHON) scripts/00_inspect_data.py --config $(CONFIG)

prepare-data:
	$(PYTHON) scripts/01_prepare_data.py --config $(CONFIG)

test:
	$(PYTHON) -m pytest -q
