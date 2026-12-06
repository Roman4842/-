FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
# стан і логи зберігаються в /app/run (змонтуйте volume, щоб не втратити при перезапуску)
WORKDIR /app/run
CMD ["python", "/app/bot.py", "--live", "--loop"]
