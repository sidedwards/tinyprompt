PACKAGE=tinyprompt

.PHONY: help install dev build sdists wheel clean

help:
	@echo "make install   - install package"
	@echo "make dev       - install in editable mode"
	@echo "make build     - build sdist and wheel"
	@echo "make clean     - remove build artifacts"

install:
	uv pip install .

dev:
	uv pip install -e .

build:
	uv build

clean:
	rm -rf dist build *.egg-info
