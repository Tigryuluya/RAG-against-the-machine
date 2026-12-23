ARGS ?= --help

export HF_HOME=${HOME}/goinfre/hf_cache
export UV_CACHE_DIR=${HOME}/goinfre/uv_cache_sshadrin
export UV_PROJECT_ENVIRONMENT=${HOME}/goinfre/uv_env_sshadrin

unexport VIRTUAL_ENV

install:
	@uv sync

run:
	@uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	rm -rf .mypy_cache .pytest_cache
	rm -rf $(HF_HOME) $(UV_CACHE_DIR) $(UV_PROJECT_ENVIRONMENT)

lint:
	@uv run flake8 src --exclude=.venv,data
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . --exclude=.venv,data
	uv run mypy src --strict