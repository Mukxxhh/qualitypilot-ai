# QualityPilot AI

**AI-assisted industrial visual inspection, quality-manual retrieval, and human-approved corrective-action automation.**

QualityPilot AI is a Python portfolio project inspired by manufacturing quality workflows. It compares a candidate component image with a golden reference, localizes visible deviations, retrieves relevant guidance from local quality manuals, generates a traceable inspection report, and proposes a corrective-action ticket for human approval.

> **Prototype disclaimer:** The default bundled computer-vision method is an explainable reference-image difference baseline. An optional PyTorch convolutional autoencoder can be trained on normal-only component images. It is not a certified defect classifier and does not establish a probability of product failure. Use it with controlled camera position, lighting, focus, and component alignment. Validate thresholds against labelled production data before any operational use. Ticket approval only records a human-review state; the application does not control machinery or release production parts.

## What it demonstrates

- Python application structure and object-oriented service design.
- Computer vision with OpenCV: preprocessing, image differences, morphology, contour localization, and anomaly scoring.
- Optional PyTorch convolutional autoencoder trained on normal-only images for reconstruction-based anomaly screening.
- Retrieval-augmented quality guidance using TF-IDF over local Markdown manuals, with an optional grounded OpenAI Responses API synthesis layer.
- Workflow automation with explicit states and a human-in-the-loop approval gate.
- FastAPI REST endpoints, Pydantic validation, SQLAlchemy persistence, and SQLite by default.
- Streamlit operator dashboard, unit tests, Docker Compose, and GitHub Actions CI.

## Architecture

```mermaid
flowchart TD
    A[Operator uploads component image] --> B[FastAPI inspection endpoint]
    B --> C[OpenCV reference-difference detector]
    C --> D[Defect regions and severity]
    D --> E[TF-IDF quality-manual retrieval]
    E --> F[Inspection report]
    D --> G[Workflow decision engine]
    G --> H{Defect detected?}
    H -- No --> I[Store passed inspection]
    H -- Yes --> J[Create proposed quality ticket]
    J --> K[Human approval endpoint]
    F --> L[SQLite inspection history]
    I --> L
    K --> L
```

## Repository layout

```text
qualitypilot-ai/
├── dashboard/                 # Streamlit operator UI
├── data/
│   ├── quality_manual/        # Small demo quality procedures for retrieval
│   └── samples/               # Generated reference and defective images
├── scripts/                  # Demo data, model training, and evaluation
├── src/qualitypilot/
│   ├── api/                   # FastAPI routes
│   ├── models/                # Optional PyTorch model architecture
│   ├── services/              # Vision, retrieval, report, workflow logic
│   ├── config.py
│   ├── database.py
│   ├── db_models.py           # SQLAlchemy persistence models
│   └── schemas.py
├── tests/
├── MODEL_CARD.md
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Quick start (Python 3.10+)

### 1. Create an environment and install

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dashboard,dev]"
# Optional: enable grounded LLM synthesis for the manual assistant
pip install -e ".[llm]"
# Optional: train and serve a PyTorch convolutional autoencoder
pip install -e ".[deep-learning]"
```

### 2. Generate the sample images

```bash
python scripts/generate_demo_data.py
```

The repository includes generated example images already. Run the command again to regenerate them.

### 3. Start the API

```bash
uvicorn qualitypilot.api.main:app --reload
```

Open the interactive API documentation at http://127.0.0.1:8000/docs and health check at http://127.0.0.1:8000/health.

### 4. Start the dashboard (second terminal)

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501. The dashboard calls the API at `http://localhost:8000` by default. Override it with `QUALITYPILOT_API_URL` if needed.

## Try the API with the bundled demo image

The default reference is `data/samples/reference_component.png`.

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/inspections" \
  -F "component_name=Machined mounting plate" \
  -F "image=@data/samples/defective_component.png"
```

Useful endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health |
| POST | `/api/v1/inspections` | Run image inspection and propose a ticket if flagged |
| GET | `/api/v1/inspections` | List recent inspections |
| GET | `/api/v1/inspections/{id}` | Get one inspection |
| POST | `/api/v1/tickets/{id}/approve` | Record human approval for manual follow-up |
| POST | `/api/v1/manual/ask` | Retrieve relevant quality-manual passages |

Example manual query:

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/manual/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"What should an operator do when a surface scratch is detected?","top_k":3}'
```

## Optional deep-learning anomaly model (PyTorch)

The default demo uses explainable reference-image comparison, so it runs without downloading weights. For a model-training extension, collect at least 10 **defect-free** images from the same component family and inspection setup, then train the normal-only convolutional autoencoder:

```bash
pip install -e ".[deep-learning]"
python scripts/train_autoencoder.py --normal-dir data/your_normal_images --epochs 25 --output models/qualitypilot_autoencoder.pt
```

Set `AUTOENCODER_CHECKPOINT=models/qualitypilot_autoencoder.pt` before starting the API to use the trained model instead of the reference-difference baseline. Evaluate it on a separate labelled validation set and tune the false-accept / false-reject trade-off before relying on results. Do not train on defective images as normal examples.

## Docker

```bash
docker compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

Stop with `docker compose down`.

## Run tests

```bash
pytest
```

## How the inspection baseline works

1. Read the golden reference and candidate image.
2. Resize the candidate to the reference dimensions (a production installation should use calibrated image registration instead).
3. Convert to grayscale and apply Gaussian blur.
4. Compute an absolute pixel difference.
5. Apply Otsu thresholding with a minimum noise floor.
6. Clean the mask with morphological operations.
7. Extract connected defect regions from contours and compute an image-area anomaly score.
8. Map the measured deviation to a review severity using transparent configurable thresholds.

The `confidence` value attached to a region is a simple contrast heuristic, **not** a calibrated model confidence. The anomaly score is the percentage of the image marked as changed, not a failure probability.

## Retrieval and workflow design

The local retrieval component indexes Markdown procedures with TF-IDF and cosine similarity. When `OPENAI_API_KEY` is configured and the optional `llm` dependency is installed, the retrieved passages can be synthesised by an LLM with source filenames. Without a key, the project works offline and returns matched source excerpts instead of inventing a procedure. The workflow engine creates a proposed ticket only when an inspection is flagged. Tickets start in `pending_approval`; a human must approve them before the ticket moves to `approved_for_manual_review`.

## Evaluate the inspection baseline

For image-level screening metrics, arrange a labelled evaluation set as `reference.png`, `good/`, and `defective/`, then run:

```bash
python scripts/evaluate_vision.py --dataset data/evaluation
```

Use held-out images and report the confusion matrix, precision, recall, and false-accept / false-reject trade-off. The optional model assumptions and limitations are documented in [MODEL_CARD.md](MODEL_CARD.md).

## Production-oriented next steps

- Train and evaluate an anomaly-detection model on labelled images (for example, MVTec AD where its license permits the intended use).
- Add camera calibration and image registration instead of resizing images to match.
- Track model/data versions, per-defect precision/recall, false reject rate, and false accept rate.
- Add authentication, authorization, audit logs, database migrations, and retention policies.
- Replace local TF-IDF with a versioned embedding model/vector database when corpus scale requires it.
- Integrate a real CMMS / ticketing API behind a permission-checked adapter and retain human approval.
- Add hardware-in-the-loop validation before any connection to factory equipment.

## Interview talking points

- **Why reference-image comparison?** It gives an explainable baseline for fixed-camera inspection and localizes the visual difference without pretending to have a trained production classifier.
- **Why FastAPI?** It exposes typed REST endpoints and generated OpenAPI documentation for integration with operator tools.
- **Why RAG?** An inspection result can retrieve relevant local procedures and show the source rather than returning ungrounded generic instructions.
- **Why human-in-the-loop?** Quality decisions can affect safety and production. The system proposes and records actions; a qualified person remains responsible for disposition.
- **How would you improve accuracy?** Build a labelled dataset, benchmark a suitable anomaly model, measure false positives/negatives, calibrate the camera, and test across shifts and product variants.

## License

MIT. The sample manuals and generated geometric images are project demo assets. Replace them with approved company procedures and licensed datasets before any commercial or operational use.
