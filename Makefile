SURFACES ?= data/surfaces.npz
DAYS ?= 3000
JOBS ?= 4

.PHONY: install test lint data surfaces experiments figures all clean

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev,live,plots]"

test:
	pytest

lint:
	ruff check src tests scripts

data:
	volsurf simulate --days $(DAYS) --out data/chain.csv.gz

surfaces:
	volsurf build --source data/chain.csv.gz --out $(SURFACES) --jobs $(JOBS)

experiments:
	bash scripts/run_experiments.sh $(SURFACES) data/chain_state.csv

figures:
	volsurf plot --surfaces $(SURFACES) --out reports/figures

all: data surfaces experiments figures

clean:
	rm -rf runs reports
