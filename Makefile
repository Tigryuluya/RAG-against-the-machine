ARGS ?= --help # usage: make run ARGS="search \"How to configure the OpenAI server?\" --k 5"

unexport VIRTUAL_ENV

export HF_HOME=${HOME}/goinfre/hf_cache
export UV_CACHE_DIR=${HOME}/goinfre/uv_cache_sshadrin
export UV_PROJECT_ENVIRONMENT=${HOME}/goinfre/uv_env_sshadrin

install:
	uv venv --clear
	uv sync

run:
	@uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -type d -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache
	rm -rf $(HF_HOME) $(UV_CACHE_DIR) $(UV_PROJECT_ENVIRONMENT)

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict