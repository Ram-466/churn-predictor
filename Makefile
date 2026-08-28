PYTHON ?= .venv/bin/python
PIP    ?= .venv/bin/pip

.PHONY: help setup data train evaluate predict api test all clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

setup: ## create the virtualenv and install dependencies
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

data: ## download (or synthesise) the raw dataset
	$(PYTHON) -c "from churn.data import load_raw; print(load_raw().shape)"

train: ## cross-validate candidates and save the best model
	$(PYTHON) -m churn.train

evaluate: ## score the saved model on the held-out test set
	$(PYTHON) -m churn.evaluate

predict: ## score the built-in example customer
	$(PYTHON) -m churn.predict --example

api: ## serve the model at http://127.0.0.1:8000/docs
	$(PYTHON) -m uvicorn churn.api:app --reload

test: ## run the test suite
	$(PYTHON) -m pytest

all: train evaluate test ## full pipeline: train, evaluate, test

clean: ## remove generated artifacts and reports
	rm -rf artifacts/*.joblib reports/*.png reports/*.json reports/*.txt .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
