FROM python:3.12-slim

WORKDIR /bot

RUN apt-get update \
    && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py ./
COPY sleight_of_hand/ ./sleight_of_hand/
COPY LICENSE ./

ENV CHIPZEN_UCI_ENGINE=/usr/games/stockfish
ENV PYTHONUNBUFFERED=1

RUN groupadd --system --gid 10001 bot \
    && useradd --system --uid 10001 --gid bot --home-dir /bot --shell /usr/sbin/nologin bot \
    && chown -R bot:bot /bot \
    && find / -xdev -perm /6000 -type f -exec chmod a-s {} +

USER 10001

ENTRYPOINT ["python", "-u", "bot.py"]
