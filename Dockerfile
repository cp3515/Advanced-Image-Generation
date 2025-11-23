# Use official Python 3.12 slim image
FROM python:3.12-slim-bookworm

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

# Create project directory
WORKDIR /code

# Copy requirements and install dependencies via uv
COPY requirements.txt /code/
RUN uv venv
RUN uv pip install -r requirements.txt

# Copy the rest of the app code
COPY ./app /code/app
COPY ./helper_lib /code/helper_lib

# Expose port 80
EXPOSE 80

# Start FastAPI server
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
