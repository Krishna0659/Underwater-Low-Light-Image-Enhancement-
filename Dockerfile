FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DEVICE=cpu HF_HUB_OFFLINE=1
WORKDIR /app
COPY requirements-eval.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1 && pip install --no-cache-dir -r requirements-eval.txt && useradd --create-home evaluator
COPY research research
COPY src src
COPY tracking/src tracking/src
USER evaluator
EXPOSE 8000
CMD ["uvicorn","research.api:app","--host","0.0.0.0","--port","8000","--workers","1","--limit-concurrency","12"]
