# Language Detection API

A machine-learning web service that detects which of 17 languages a text is written in. I trained a scikit-learn model, wrapped it in a FastAPI service, packaged it with Docker and deployed it on Railway, with a web frontend on top.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)

## Main result

- **Accuracy: 97.8%** (0.97824) on a 20% held-out test split, across 17 languages.
- **Deployed and working:** the API runs in a Docker container on Railway, and a web frontend calls it.

**Live demo:** https://tongue-twinkle-text.lovable.app
**API docs (Swagger UI):** https://fastapi-ml-intro-production.up.railway.app/docs

![The language-detection web app](docs/demo.png)
*The frontend (interface in Russian: "Which language is this?"). It sends the text to the API and shows the predicted language and the response time.*

## How it works

```
Frontend (Lovable)  →  FastAPI  POST /predict  →  scikit-learn pipeline  →  {"language": "Italian"}
                       └──────── Docker container on Railway ────────┘
```

1. The user types text on the website.
2. The website sends it to the API with a `POST` request.
3. The API passes the lowercased text to the trained pipeline and returns the predicted language.

## Model

- **Dataset:** [Language Detection](https://www.kaggle.com/datasets/basilb2s/language-detection) on Kaggle (CC0: Public Domain). 10,337 texts in 17 languages, from 63 texts (the smallest language) to 1,385 (the largest).
- **Languages:** Arabic, Danish, Dutch, English, French, German, Greek, Hindi, Italian, Kannada, Malayalam, Portuguese, Russian, Spanish, Swedish, Tamil, Turkish.
- **Approach:** a bag-of-words `CountVectorizer` followed by `MultinomialNB` (multinomial Naive Bayes), in one scikit-learn `Pipeline`, trained on 80% of the texts and tested on the other 20%. The training approach follows [basil-b2s/Language-Detector](https://github.com/basil-b2s/Language-Detector).
- **Saved model:** `trained_pipeline-0.1.0.pkl` (9.8 MB), saved with `pickle` from scikit-learn 1.6.1. The training notebook isn't included in this repository.

## API

### `GET /`
Health check.
```json
{"status": "OK", "version": 2}
```

### `POST /predict`
Request:
```json
{"text": "Ciao, come stai?"}
```
Response:
```json
{"language": "Italian"}
```

Example with `curl`:
```bash
curl -X POST https://fastapi-ml-intro-production.up.railway.app/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Ciao, come stai?"}'
```

## Run locally

### With Docker (tested)
```bash
docker build -t language-api .
docker run -p 8000:8000 language-api
```
Then open http://127.0.0.1:8000/docs. I tested this by building the image and calling `/`, `/docs` and `/predict` with Italian, Portuguese, Swedish and English sentences; all four were detected correctly.

### With Python
Use Python 3.12, the same version as the Docker image. (Not tested separately; the Docker route above is the tested one.)
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn main:app --reload
```
Then open http://127.0.0.1:8000/docs.

## Deployment

The repository is connected to **Railway**. Every push to `main` rebuilds the Docker image and redeploys the API. The container reads its port from Railway's `PORT` environment variable (8000 by default).

## Limitations

- **The text-cleaning step isn't applied.** The training notebook builds a cleaned copy of the texts (punctuation and digits removed, lowercased), but the model is trained on the raw texts, so that cleaning has no effect. (The vectorizer still lowercases and ignores punctuation by itself, but digits stay in.)
- **97.8% can't be reproduced exactly.** The train/test split was made without a fixed `random_state`, so retraining gives a slightly different split and score.
- **About 0.7% of the texts are exact duplicates** (70 of 10,337). Some may fall on both sides of the split, which can make the test score a little optimistic.
- **Unbalanced languages.** Some languages have far fewer examples than others (63 vs 1,385), so accuracy per language may vary. Only the overall accuracy was measured.
- **Short or mixed-language texts** were not tested separately; a bag-of-words model has little to go on with one or two words.
- **Pickle files run code when loaded.** Only load `.pkl` files from sources you trust. This API only loads its own model file.

## Project structure

```
language-detection-api/
├── main.py                       # FastAPI app: loads the model, defines the endpoints
├── trained_pipeline-0.1.0.pkl    # trained scikit-learn pipeline
├── requirements.txt              # Python dependencies
├── Dockerfile                    # container used on Railway
├── compose.yaml                  # run with Docker Compose
├── compose.debug.yaml            # run with a debugger attached (port 5678)
├── docs/demo.png                 # screenshot of the frontend
├── .vscode/                      # VS Code Docker debug configuration
├── .dockerignore
└── .gitignore
```

## Author

Solo project by Feruza Shamshimetova, for my AI lab probation period (ML track). The task: learn Docker and FastAPI, deploy an ML model, and build a frontend with AI.

## AI use

The frontend was generated with Lovable (as the task required). Claude was used to help me learn Docker/FastAPI and debug the setup. I trained the model, built the API and deployed it myself.

## Credits and license

The training approach follows [basil-b2s/Language-Detector](https://github.com/basil-b2s/Language-Detector). The dataset is [Language Detection](https://www.kaggle.com/datasets/basilb2s/language-detection) by basilb2s (CC0).

The code in this repository is released under the [MIT License](LICENSE).
