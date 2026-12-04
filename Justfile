set shell := ["bash", "-euo", "pipefail", "-c"]

default: setup

# Install all dependencies (consumer, API, producer, tests).
setup:
    uv sync --locked

# Start Postgres (with pgvector) and RabbitMQ, and wait until both are healthy.
up:
    docker compose up -d --wait

# Stop everything and delete the volumes.
down:
    docker compose down -v

# Replay the registry feed onto the company-events queue.
publish:
    uv run python -m producer.publish

# Compare embedding models against the feed's ground truth (add --check for the regression gate).
eval *args:
    uv run python -m eval.bakeoff {{args}}

# Consume company-events into Postgres (Ctrl-C to stop; add `--drain 5` to exit once the queue is empty).
consume *args:
    uv run python -m similar.consumer {{args}}

# Run all tests (integration tests need `just up`; they use their own database and queue).
test *args:
    uv run pytest {{args}}

# Run only the tests that need no services.
test-unit *args:
    uv run pytest tests/unit {{args}}

# Serve the similar-companies API on http://localhost:8000 (docs at /docs).
serve *args:
    uv run uvicorn similar.api:app --port 8000 {{args}}

# Lint, check formatting and type-check.
lint:
    uv run ruff check .
    uv run ruff format --check .
    uv run pyrefly check
