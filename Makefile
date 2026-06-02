.PHONY: install dev test lint eval run index docker-build docker-run

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

test:
	pytest

lint:
	ruff check .

eval:
	python eval/run_eval.py

index:
	python scripts/build_index.py

run:
	PYTHONPATH=src python -m support_assistant.app

docker-build:
	docker build -t nimbus-support-assistant .

docker-run:
	docker run --rm -p 8000:8000 nimbus-support-assistant
