FROM python:3.12-slim


WORKDIR /app


RUN apt-get update && apt-get install -y build-essential gcc libpq-dev --no-install-recommends \
&& rm -rf /var/lib/apt/lists/*


COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt


# expose port 5000
EXPOSE 5000


# Entrypoint will use env vars defined in docker-compose
CMD ["sh", "-c", "mlflow server --backend-store-uri $BACKEND_STORE_URI --default-artifact-root $DEFAULT_ARTIFACT_ROOT --host 0.0.0.0 --port 5000"]