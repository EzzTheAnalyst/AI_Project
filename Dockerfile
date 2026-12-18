# ---- stage 1: run the pipeline and package a release -------------------------
FROM python:3.12-slim AS build
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# offline by default; pass --build-arg MODE=live (plus WEATHERAPI_KEY) for real data
ARG MODE=offline
RUN PYTHONPATH=src python -m f1pipe run --mode ${MODE} \
 && python deploy/package_release.py --out /release

# ---- stage 2: tiny runtime that only serves the immutable release ------------
FROM python:3.12-slim AS runtime
RUN useradd --create-home app
WORKDIR /srv
COPY --from=build /release ./release
COPY deploy/app.py .
USER app
ENV RELEASE_DIR=/srv/release PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8080/health')"
CMD ["python", "app.py"]
