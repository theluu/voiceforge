.PHONY: install run test lint init

install:
	python -m pip install -e '.[dev]'

init:
	voiceforge init

run:
	uvicorn voiceforge.api:app --reload

test:
	pytest -q

lint:
	ruff check .

