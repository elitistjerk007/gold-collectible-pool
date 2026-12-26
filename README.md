# Gold Collectible Pool

A temporary, shared inventory pool for the 10 Gold collectible recipes.

## Included
- 30 supplied collectible reference PNGs.
- The supplied `Gold Collectible Recipes.xlsx` workbook.
- Masked multiscale image matching (reference images are searched at 0.40x–2.20x).
- Lower-left magnifying-glass overlay exclusion during matching.
- Automatic focus on the largest gold inventory panel in a larger desktop screenshot, reducing unrelated UI scanning.
- Repeated-item counting; no stack-number reading.
- Ignore-anything-not-in-the-30-item-catalog behavior.
- Shared sessions: create a session, share its 8-character code, and let players join.
- Each player can submit up to 12 screenshots at once. A later submission replaces that player's earlier submission.
- Recipe package calculation and deterministic player contribution allocation.
- In-memory session data only; automatic expiry after 6 hours without activity.

## Run locally

Python 3.14 is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000.

## Run with Docker

```bash
docker build -t gold-collectible-pool .
docker run --rm -p 8000:8000 gold-collectible-pool
```

Then open http://localhost:8000.

## Session behavior and deployment notes

- Session contents live only in the running application process. They are not written to disk or a database.
- A session is removed after 6 hours without activity. Restarting/redeploying the app clears all sessions.
- The app must run as a **single process / single worker** because session state is in memory. The Docker command enforces one worker.
- Anyone who knows a session code can join and see its shared results. Share codes only with the intended group.
- The current package uses an 8-character random session code, not account login or per-user authentication.
- The service is prepared as a portable Docker app; no hosting provider configuration or public deployment has been performed.

## Recognition limitations

This is classical image-template matching, not a trained object-detection model. Multiscale matching handles different displayed item sizes and ignores the magnifying-glass overlay region. It still needs validation against more screenshots, particularly different game UI scales, compression, lighting, and partially obscured inventory tiles. Check the annotated results and totals before relying on them for a collection turn-in.

## API health check

`GET /health` returns service status and loaded catalog counts.

## Run built-in checks

```bash
python -m unittest test_app.py
```

The included `validation/` folder contains annotated outputs from the two supplied sample screenshots. These are smoke-test artifacts, not a guarantee that every possible screenshot will be recognized perfectly.
