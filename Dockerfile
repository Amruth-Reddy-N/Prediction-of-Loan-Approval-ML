
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate data, train, and run API
# docker build -t loan-approval .
# docker run -p 8000:8000 loan-approval

CMD ["bash", "-lc", "python scripts/generate_synthetic_data.py && python -m src.train && uvicorn app.api:app --host 0.0.0.0 --port 8000"]
