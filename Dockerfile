FROM python:3.13-slim

WORKDIR /app

COPY flask_app/requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY flask_app/ /app/flask_app/
COPY src/ /app/src/
COPY models/vectorizer.pkl /app/models/vectorizer.pkl

RUN python -m nltk.downloader -d /usr/local/share/nltk_data stopwords wordnet
ENV NLTK_DATA=/usr/local/share/nltk_data

EXPOSE 5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--timeout", "120", "flask_app.app:app"]
