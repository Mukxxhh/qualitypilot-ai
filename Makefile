.PHONY: install demo test lint api dashboard up down

install:
	python -m pip install -e '.[dashboard,dev]'

demo:
	python scripts/generate_demo_data.py

api:
	uvicorn qualitypilot.api.main:app --reload

dashboard:
	streamlit run dashboard/app.py

test:
	pytest

lint:
	ruff check src tests dashboard scripts

up:
	docker compose up --build

down:
	docker compose down
