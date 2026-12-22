FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Build the data, model and page, then run the same gate and smoke tests as a local deploy.
# If any of them fails, no image is produced.
RUN python -m f1pipeline run && python -m f1pipeline deploy
RUN useradd --no-create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["python", "-m", "f1pipeline", "serve", "--host", "0.0.0.0", "--port", "8000"]
