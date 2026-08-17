FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train once at build time so the image ships with a ready model.
# (In production this would instead pull a versioned model artifact
# from a model registry / object store.)
RUN python data/generate_data.py && python src/train.py

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
