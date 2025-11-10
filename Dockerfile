# ===============================================================================
# ASSIGNMENT COMPONENT: Reproducibility and Deployment
# ===============================================================================
# This Dockerfile enables the application to run on any machine with Docker
# Assignment Section 4: Dockerfile for reproducibility
# Usage: 
#   docker build -t forecasting-app .
#   docker run -p 5000:5000 forecasting-app
# ===============================================================================

# Use official Python runtime as base image
FROM python:3.10-slim

# Set maintainer information
LABEL maintainer="student@university.edu"
LABEL description="Stock/Crypto/ForEx Forecasting Application"

# Set working directory in container
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt
# Copy application files into container
COPY app.py .
COPY models.py .
COPY database.py .
COPY data_fetcher.py .
COPY run_tests.py .

# Create templates directory and copy frontend
RUN mkdir -p templates
COPY templates/ templates/

# Create directory for database file
RUN mkdir -p /app/data

# Expose port 5000 for Flask application
EXPOSE 5000

# Set environment variable for Flask
ENV FLASK_APP=app.py
ENV FLASK_ENV=production

# Health check to ensure container is running properly
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:5000')" || exit 1

# Run the application
CMD ["python", "app.py"]

# ===============================================================================
# Docker Commands Cheat Sheet:
# ===============================================================================
# Build image:
#   docker build -t forecasting-app .
#
# Run container:
#   docker run -p 5000:5000 forecasting-app
#
# Run with volume (persist database):
#   docker run -p 5000:5000 -v $(pwd)/data:/app/data forecasting-app
#
# Run in background:
#   docker run -d -p 5000:5000 --name forecasting forecasting-app
#
# View logs:
#   docker logs forecasting
#
# Stop container:
#   docker stop forecasting
#
# Remove container:
#   docker rm forecasting
# ===============================================================================