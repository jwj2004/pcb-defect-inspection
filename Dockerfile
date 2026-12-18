FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY . .

ENV PCB_DB_DIALECT=mysql \
    MYSQL_HOST=mysql \
    MYSQL_PORT=3306 \
    MYSQL_USER=pcb \
    MYSQL_PASSWORD=pcb123456 \
    MYSQL_DATABASE=pcb_aoi \
    PCB_API_PORT=8000 \
    PYTHONPATH=/app

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
