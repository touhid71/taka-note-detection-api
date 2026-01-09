FROM python:3.10-slim

WORKDIR /app

# 🔧 Install system dependencies for OpenCV and YOLO
RUN apt-get update && apt-get install -y \
    git \
    curl \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip to the latest version
RUN pip install --upgrade pip

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all files from the local 'app' folder directly to the container's '/app' directory
COPY ./app /app

# Ensure the weights directory exists and the model file is in place to avoid FileNotFoundError
RUN mkdir -p /app/weights && cp /app/weights/best.pt /app/weights/best.pt || true

# Expose port 8000 for the FastAPI/Uvicorn application
EXPOSE 8000

# Set the command to run the FastAPI app using Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]