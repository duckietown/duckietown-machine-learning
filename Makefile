PYTHON ?= python3
tag = duckietown-machine-learning

.PHONY: test lint build test-docker

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src benchmarks
	$(PYTHON) -m black --check src benchmarks

build:
	docker build -t $(tag) .

test-docker: build
	docker run --rm $(tag)
