FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=3001
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home agent
COPY backend ./backend
COPY web ./web
COPY skills ./skills
COPY database/migrations ./database/migrations
COPY run.py ./
RUN mkdir -p .runtime && chown -R agent:agent /app
USER agent
EXPOSE 3001
CMD ["python", "run.py", "--no-web"]
