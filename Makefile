.PHONY: install run debug clean lint lint-strict serve

install:
	uv sync

run:
	uv run python -m src index

debug:
	uv run python -m pdb -m src index

clean:
	find . -type d -name __pycache__ -not -path "./.venv/*" -not -path "./data/*" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

serve:
	uv run python -m src serve
