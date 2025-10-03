# Choose base image
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app/src:${PYTHONPATH}

# Set working directory
WORKDIR /app

# Copy requirement file
COPY requirements.txt .

# Install requirements
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r requirements.txt && \
    python -c "from langchain_huggingface import HuggingFaceEmbeddings; embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')"

# Copy app to image
COPY . /app/

# Expose port
EXPOSE 8080

# Run the api
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]