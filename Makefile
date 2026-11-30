PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3.11)
CONFIG ?= configs/data.yaml
export PYTHONPATH := src

.PHONY: smoke inspect-data prepare-data stage-models extract-features train test

smoke:
	$(PYTHON) scripts/00_smoke.py --config $(CONFIG)

inspect-data:
	$(PYTHON) scripts/00_inspect_data.py --config $(CONFIG)

prepare-data:
	$(PYTHON) scripts/01_prepare_data.py --config $(CONFIG)

stage-models:
	$(PYTHON) scripts/02_extract_features.py --stage-models

extract-features:
	$(PYTHON) scripts/02_extract_features.py

train:
	$(PYTHON) scripts/03_train.py

test:
	$(PYTHON) -m pytest -q
