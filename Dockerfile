FROM python:3.11-slim

WORKDIR /app

# Install build dependencies for XGBoost and system tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project code and artifacts
COPY . .

# Ensure startup script has execution permissions
RUN chmod +x start.sh

# Expose FastAPI (8000) and Streamlit (8501) ports
EXPOSE 8000 8501

# Run the launcher
CMD ["./start.sh"]