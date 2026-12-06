PYTHON ?= python3
PYTHONPATH := src

.PHONY: run test bench replay docker-build docker-run clean

run:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mm_engine run

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mm_engine bench --ticks 25000

replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m mm_engine replay --data data/sample_order_flow.csv

docker-build:
	docker build -t yubi-mm-agent:latest .

docker-run: docker-build
	docker run --rm yubi-mm-agent:latest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache *.egg-info build dist
