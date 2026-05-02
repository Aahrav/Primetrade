FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY run.py .
COPY config_loader.py .
COPY data_loader.py .
COPY signal_generator.py .
COPY metrics_writer.py .
COPY logger.py .
COPY config.yaml .
COPY data.csv .

# Default command
CMD ["python", "run.py", \
     "--input", "data.csv", \
     "--config", "config.yaml", \
     "--output", "metrics.json", \
     "--log-file", "pipeline.log"]
