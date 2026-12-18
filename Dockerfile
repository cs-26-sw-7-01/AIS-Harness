# The backend: the FastAPI server with only the packages it needs (no dev or analysis groups).
#   docker build -t sw7-backend .
# The QoS experiment runs other commands from this image too, see deploy/k8s/qos.yaml.
FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.19 /uv /bin/uv

WORKDIR /app
# Compiling the bytecode at build time makes the container start faster.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1

# The dependencies first, so that changing the code does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-default-groups

COPY . .
ENV PATH="/app/.venv/bin:$PATH"
RUN useradd --create-home app
USER app

EXPOSE 8080
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
