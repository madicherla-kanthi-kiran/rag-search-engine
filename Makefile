PYTHON ?= python3

.PHONY: test bench demo serve clean

test:
	$(PYTHON) -m pytest tests -q

bench:
	$(PYTHON) scripts/benchmark.py

demo:
	$(PYTHON) -m ragsearch index examples/corpus --out index.json
	$(PYTHON) -m ragsearch search index.json "combining ranked lists score calibration" -k 3
	$(PYTHON) -m ragsearch eval index.json examples/queries.json

serve:
	$(PYTHON) -m ragsearch.api

clean:
	rm -f index.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache
