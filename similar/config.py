"""Connection settings from the environment.

Defaults point at the docker-compose services and honour the same port variables as the brief."""

import os

POSTGRES_PORT = os.environ.get("POSTGRES_PORT", "5432")
RABBITMQ_PORT = os.environ.get("RABBITMQ_PORT", "5672")

DATABASE_URL = os.environ.get("DATABASE_URL", f"postgresql://postgres:postgres@localhost:{POSTGRES_PORT}/companies")
RABBITMQ_URL = os.environ.get("RABBITMQ_URL", f"amqp://guest:guest@localhost:{RABBITMQ_PORT}/")
QUEUE = os.environ.get("COMPANY_EVENTS_QUEUE", "company-events")
