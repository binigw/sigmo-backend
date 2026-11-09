FROM python:3.13.16-slim@sha256:70729b46c69b4f1e97c4822c1af3df53a1476cf5ddc6c087c0c10bc3a5678c2f

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2

COPY requirements.txt ./
# The lock was validated with this pip release. Binary-only installation
# prevents an accidental source build from exhausting a Render free instance.
RUN python -m pip install --no-cache-dir --upgrade "pip==26.2.1" \
    && python -m pip install --no-cache-dir --only-binary=:all: \
        -r requirements.txt

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY app.py ./
COPY backend ./backend
COPY models ./models

# Deterministic large-artifact fetch (tag-pinned revision), followed by
# checksum verification so a partial/corrupt download can never boot.
ARG ARTIFACT_BASE=https://huggingface.co/Bini-K/sigmo-backend/resolve/v6.20260925.045900
ARG MODEL_UBJ_SHA256=45540994dbb3aeb77aa85d322349b8e1adcfa1a385d587d0eed337fc24822dab
ARG GATE_JOBLIB_SHA256=2f3896268bbe7d78e5fcc116b6f8e35dbdecc4c32cf597b5869b793138d0edde
RUN curl -fsSL --retry 3 --retry-all-errors \
        -o models/v6.20260925.045900/model.ubj \
        "$ARTIFACT_BASE/models/v6.20260925.045900/model.ubj" \
    && curl -fsSL --retry 3 --retry-all-errors \
        -o models/v6.20260925.045900/gate.joblib \
        "$ARTIFACT_BASE/models/v6.20260925.045900/gate.joblib" \
    && printf '%s  %s\n' "$MODEL_UBJ_SHA256" \
        models/v6.20260925.045900/model.ubj \
        | sha256sum -c - \
    && printf '%s  %s\n' "$GATE_JOBLIB_SHA256" \
        models/v6.20260925.045900/gate.joblib \
        | sha256sum -c -

# HF Spaces runs containers as UID 1000. Keeping the same unprivileged user
# is also appropriate on Render.
RUN useradd -m -u 1000 user
USER user

EXPOSE 7860
CMD ["python", "app.py"]
