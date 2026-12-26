from __future__ import annotations

import io
import secrets
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
cv2.setNumThreads(1)
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool
from openpyxl import load_workbook
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "reference_images"
RECIPE_FILE = ROOT / "Gold Collectible Recipes.xlsx"
SESSION_TTL_SECONDS = 6 * 60 * 60
COARSE_SCALES = [round(x, 2) for x in np.arange(0.40, 2.201, 0.10)]
FINE_SCALES = [round(x, 2) for x in np.arange(0.40, 2.201, 0.05)]
DEFAULT_THRESHOLD = 0.84
ITEM_THRESHOLDS = {"Nightfall Collectible Knife": 0.75}


def read_recipes(path: Path = RECIPE_FILE) -> list[dict[str, Any]]:
    wb = load_workbook(path, data_only=True, read_only=True)
    ws = wb[wb.sheetnames[0]]
    recipes: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for row in ws.iter_rows(values_only=True):
        values = list(row[:3]) + [None] * max(0, 3 - len(row[:3]))
        a, b, c = values[:3]
        if isinstance(a, str) and a.strip().casefold().startswith("collection"):
            current = {"name": a.strip(), "items": []}
            recipes.append(current)
        elif current:
            for value in (a, b, c):
                if isinstance(value, str) and value.strip():
                    current["items"].append(value.strip())
    wb.close()
    return recipes


def load_templates() -> list[dict[str, Any]]:
    templates = []
    for path in sorted(IMAGE_DIR.glob("*.png"), key=lambda p: p.name.casefold()):
        rgba = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            continue
        bgr = rgba[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        mask = np.ones((h, w), dtype=np.uint8)
        border = max(1, round(min(h, w) * 0.025))
        mask[:border, :] = 0
        mask[-border:, :] = 0
        mask[:, :border] = 0
        mask[:, -border:] = 0
        # Ignore the lower-left magnifying-glass area in every reference match.
        mask[max(0, h - max(16, round(h * 0.27))):, :max(0, min(w, round(w * 0.27)))] = 0
        templates.append({"name": path.stem, "gray": gray, "mask": mask, "height": h, "width": w})
    return templates


def validate_catalog(recipes: list[dict[str, Any]], templates: list[dict[str, Any]]) -> None:
    recipe_items = {item.casefold() for recipe in recipes for item in recipe["items"]}
    image_items = {item["name"].casefold() for item in templates}
    missing_images = sorted(recipe_items - image_items)
    extra_images = sorted(image_items - recipe_items)
    if missing_images or extra_images:
        raise RuntimeError(f"Catalog mismatch. Missing reference images: {missing_images}; images absent from recipes: {extra_images}")
    if len(recipe_items) != sum(len(r["items"]) for r in recipes):
        raise RuntimeError("An item appears in more than one recipe or is duplicated within a recipe. This version expects unique recipe items.")


RECIPES = read_recipes()
TEMPLATES = load_templates()
validate_catalog(RECIPES, TEMPLATES)
CANONICAL_ITEM_NAME = {t["name"].casefold(): t["name"] for t in TEMPLATES}


def _rect_sum(integral: np.ndarray, x0: int, y0: int, x1: int, y1: int, out_h: int, out_w: int) -> np.ndarray:
    return (
        integral[y1:y1 + out_h, x1:x1 + out_w]
        - integral[y0:y0 + out_h, x1:x1 + out_w]
        - integral[y1:y1 + out_h, x0:x0 + out_w]
        + integral[y0:y0 + out_h, x0:x0 + out_w]
    )


def masked_zncc(image_gray: np.ndarray, integral: np.ndarray, integral_sq: np.ndarray,
                template_gray: np.ndarray, scale_width: int, scale_height: int) -> np.ndarray | None:
    """Masked zero-mean correlation; integral images avoid two extra template scans."""
    h, w = template_gray.shape
    border = max(1, round(min(scale_height, scale_width) * 0.025))
    overlay_h = max(16, round(scale_height * 0.27))
    overlay_w = max(1, round(scale_width * 0.27))
    mask = np.ones((scale_height, scale_width), dtype=np.uint8)
    mask[:border, :] = 0
    mask[-border:, :] = 0
    mask[:, :border] = 0
    mask[:, -border:] = 0
    mask[max(0, scale_height - overlay_h):, :min(scale_width, overlay_w)] = 0

    m = mask.astype(np.float32)
    n = float(m.sum())
    if n <= 0:
        return None
    t = template_gray.astype(np.float32)
    mean_t = float((t * m).sum() / n)
    centered_t = (t - mean_t) * m
    var_t = float((((t - mean_t) ** 2) * m).sum())
    if var_t < 1e-6:
        return None

    cross = cv2.matchTemplate(image_gray, centered_t, cv2.TM_CCORR)
    out_h, out_w = cross.shape
    x0 = y0 = border
    x1 = scale_width - border
    y1 = scale_height - border
    sum_i = _rect_sum(integral, x0, y0, x1, y1, out_h, out_w)
    sum_i2 = _rect_sum(integral_sq, x0, y0, x1, y1, out_h, out_w)

    # Subtract the lower-left magnifying-glass region from the rectangular sum.
    overlay_x0 = border
    overlay_y0 = max(border, scale_height - overlay_h)
    overlay_x1 = min(scale_width - border, overlay_w)
    overlay_y1 = scale_height - border
    if overlay_x1 > overlay_x0 and overlay_y1 > overlay_y0:
        sum_i -= _rect_sum(integral, overlay_x0, overlay_y0, overlay_x1, overlay_y1, out_h, out_w)
        sum_i2 -= _rect_sum(integral_sq, overlay_x0, overlay_y0, overlay_x1, overlay_y1, out_h, out_w)

    var_i = np.maximum(sum_i2 - (sum_i * sum_i / n), 0.0)
    scores = cross / np.sqrt(np.maximum(var_i * var_t, 1e-6))
    scores[var_i < 100.0] = -1.0
    return np.clip(scores, -1.0, 1.0)


def box_iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah, _ = a
    bx, by, bw, bh, _ = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def non_max_suppression(candidates: list[tuple], threshold: float = 0.25) -> list[tuple]:
    kept: list[tuple] = []
    for candidate in sorted(candidates, key=lambda c: c[4], reverse=True):
        if all(box_iou(candidate, other) < threshold for other in kept):
            kept.append(candidate)
    return kept



def find_inventory_region(rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Find the largest contiguous gold inventory panel to avoid scanning desktop/UI chrome."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)
    gold = ((hue >= 15) & (hue <= 35) & (saturation > 80) & (value > 60)).astype(np.uint8) * 255
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(gold, 8)
    image_area = rgb.shape[0] * rgb.shape[1]
    min_area = max(6000, int(image_area * 0.004))
    candidates = []
    for x, y, w, h, area in stats[1:count]:
        aspect = w / max(h, 1)
        if area >= min_area and w >= 80 and h >= 80 and 0.40 <= aspect <= 2.10:
            candidates.append((int(area), int(x), int(y), int(w), int(h)))
    if not candidates:
        return rgb, 0, 0
    _, x, y, w, h = max(candidates)
    pad = max(6, int(min(w, h) * 0.025))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(rgb.shape[1], x + w + pad), min(rgb.shape[0], y + h + pad)
    return rgb[y0:y1, x0:x1], x0, y0

def recognize_image(pil_image: Image.Image) -> tuple[dict[str, int], Image.Image, list[dict[str, Any]]]:
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")
    rgb = np.asarray(pil_image)
    search_rgb, offset_x, offset_y = find_inventory_region(rgb)
    gray = cv2.cvtColor(cv2.cvtColor(search_rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY).astype(np.float32)
    integral = cv2.integral(gray, sdepth=cv2.CV_64F)
    integral_sq = cv2.integral(gray * gray, sdepth=cv2.CV_64F)

    def scan(scales: list[float]):
        candidates_by_item: dict[str, list[tuple]] = {}
        scale_support: dict[float, set[str]] = defaultdict(set)
        scale_hits: dict[float, int] = defaultdict(int)
        scale_scores: dict[float, float] = defaultdict(float)
        for template in TEMPLATES:
            name = template["name"]
            base_gray = template["gray"]
            base_h, base_w = base_gray.shape
            threshold = ITEM_THRESHOLDS.get(name, DEFAULT_THRESHOLD)
            item_candidates: list[tuple] = []
            for scale in scales:
                sw, sh = int(round(base_w * scale)), int(round(base_h * scale))
                if sw > gray.shape[1] or sh > gray.shape[0] or sw < 24 or sh < 24:
                    continue
                interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                scaled = cv2.resize(base_gray, (sw, sh), interpolation=interpolation)
                response = masked_zncc(gray, integral, integral_sq, scaled, sw, sh)
                if response is None:
                    continue
                local_max = cv2.dilate(response, np.ones((9, 9), np.uint8))
                ys, xs = np.where((response >= threshold) & (response >= local_max - 1e-6))
                if len(xs):
                    scale_support[scale].add(name)
                    scale_hits[scale] += len(xs)
                    scale_scores[scale] += float(np.max(response))
                    item_candidates.extend((int(x), int(y), sw, sh, float(response[y, x]), scale) for y, x in zip(ys, xs))
            candidates_by_item[name] = item_candidates
        return candidates_by_item, scale_support, scale_hits, scale_scores

    # First identify the common inventory-tile scale. All catalog items use the
    # same game tile scale, even when an item occupies multiple slots.
    scanned = scan(COARSE_SCALES)
    candidates_by_item, scale_support, scale_hits, scale_scores = scanned
    if scale_support:
        best_scale = max(scale_support, key=lambda scale: (
            len(scale_support[scale]), scale_hits[scale], scale_scores[scale]
        ))
        # Small screenshots can land between coarse scale steps; refine those.
        if len(scale_support[best_scale]) < 10:
            candidates_by_item, scale_support, scale_hits, scale_scores = scan(FINE_SCALES)
            if scale_support:
                best_scale = max(scale_support, key=lambda scale: (
                    len(scale_support[scale]), scale_hits[scale], scale_scores[scale]
                ))
    else:
        best_scale = None

    all_hits: list[tuple] = []
    counts: dict[str, int] = {}
    for name, candidates in candidates_by_item.items():
        if best_scale is None:
            selected = []
        else:
            selected = [c[:5] for c in candidates if abs(c[5] - best_scale) <= 0.061]
        hits = non_max_suppression(selected)
        counts[name] = len(hits)
        all_hits.extend((name, *hit) for hit in hits)

    annotated = rgb.copy()
    for _, x, y, w, h, score in all_hits:
        cv2.rectangle(annotated, (x + offset_x, y + offset_y), (x + offset_x + w, y + offset_y + h), (30, 220, 80), 2)
    rows = [{"item": name, "count": count} for name, count in sorted(counts.items(), key=lambda kv: kv[0].casefold()) if count]
    return {row["item"]: row["count"] for row in rows}, Image.fromarray(annotated), rows


# Inventory is held only in process memory and automatically expires.
SESSIONS: dict[str, dict[str, Any]] = {}
LOCK = threading.RLock()
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def cleanup_sessions() -> None:
    now = time.time()
    expired = [code for code, session in SESSIONS.items() if now - session["last_activity"] > SESSION_TTL_SECONDS]
    for code in expired:
        del SESSIONS[code]


def new_code() -> str:
    while True:
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
        if code not in SESSIONS:
            return code


def normalize_counts(counts: dict[str, int]) -> dict[str, int]:
    result = {template["name"]: 0 for template in TEMPLATES}
    for name, count in counts.items():
        if name in result:
            result[name] = int(count)
    return result


def calculate_results(session: dict[str, Any]) -> dict[str, Any]:
    player_list = list(session["players"].values())
    totals = {template["name"]: 0 for template in TEMPLATES}
    for player in player_list:
        for item, count in player["counts"].items():
            totals[item] += count

    collections = []
    player_contributions: dict[str, dict[str, int]] = {p["id"]: defaultdict(int) for p in player_list}
    for recipe in RECIPES:
        canonical_items = [CANONICAL_ITEM_NAME[item.casefold()] for item in recipe["items"]]
        package_count = min((totals.get(item, 0) for item in canonical_items), default=0)
        collections.append({"name": recipe["name"], "packages": package_count, "items": recipe["items"]})
        # Allocate exactly the required quantity for each package, in join order.
        for item in canonical_items:
            remaining = package_count
            for player in player_list:
                available = player["counts"].get(item, 0)
                take = min(available, remaining)
                if take:
                    player_contributions[player["id"]][item] += take
                    remaining -= take
                if remaining <= 0:
                    break

    contributors = []
    for player in player_list:
        items = [{"item": item, "count": count} for item, count in sorted(player_contributions[player["id"]].items(), key=lambda kv: kv[0].casefold()) if count]
        contributors.append({"id": player["id"], "name": player["name"], "submitted": player["submitted"], "contributions": items})

    return {
        "session_code": session["code"],
        "expires_in_seconds": max(0, int(SESSION_TTL_SECONDS - (time.time() - session["last_activity"]))),
        "players": [{"id": p["id"], "name": p["name"], "submitted": p["submitted"]} for p in player_list],
        "collections": collections,
        "total_packages": sum(c["packages"] for c in collections),
        "item_totals": [{"item": item, "count": count} for item, count in sorted(totals.items(), key=lambda kv: kv[0].casefold()) if count],
        "contributions": contributors,
    }


app = FastAPI(title="Gold Collectible Pool", docs_url=None, redoc_url=None)


@app.get("/health")
def health():
    return {"status": "ok", "reference_images": len(TEMPLATES), "collections": len(RECIPES), "recognition": "masked multiscale template matching"}


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(HTML)


@app.post("/api/sessions")
def create_session(name: str = Form(...)):
    name = name.strip()[:32]
    if not name:
        raise HTTPException(400, "Enter a player name.")
    with LOCK:
        cleanup_sessions()
        code = new_code()
        player_id = secrets.token_urlsafe(12)
        session = {"code": code, "created_at": time.time(), "last_activity": time.time(), "players": {}}
        session["players"][player_id] = {"id": player_id, "name": name, "counts": normalize_counts({}), "submitted": False, "images": 0}
        SESSIONS[code] = session
        return {"code": code, "player_id": player_id, "player_name": name}


@app.post("/api/sessions/{code}/join")
def join_session(code: str, name: str = Form(...)):
    name = name.strip()[:32]
    if not name:
        raise HTTPException(400, "Enter a player name.")
    code = code.strip().upper()
    with LOCK:
        cleanup_sessions()
        session = SESSIONS.get(code)
        if not session:
            raise HTTPException(404, "Session not found or expired. Check the code.")
        if any(p["name"].casefold() == name.casefold() for p in session["players"].values()):
            raise HTTPException(409, "That player name is already in use in this session.")
        player_id = secrets.token_urlsafe(12)
        session["players"][player_id] = {"id": player_id, "name": name, "counts": normalize_counts({}), "submitted": False, "images": 0}
        session["last_activity"] = time.time()
        return {"code": code, "player_id": player_id, "player_name": name}


@app.get("/api/sessions/{code}")
def get_session(code: str):
    code = code.strip().upper()
    with LOCK:
        cleanup_sessions()
        session = SESSIONS.get(code)
        if not session:
            raise HTTPException(404, "Session not found or expired.")
        session["last_activity"] = time.time()
        return calculate_results(session)


@app.post("/api/sessions/{code}/players/{player_id}/upload")
async def upload_inventory(code: str, player_id: str, files: list[UploadFile] = File(...)):
    code = code.strip().upper()
    if not files:
        raise HTTPException(400, "Choose at least one screenshot.")
    if len(files) > 12:
        raise HTTPException(400, "Upload up to 12 screenshots at a time.")

    aggregate = normalize_counts({})
    annotated_first: Image.Image | None = None
    uploaded_count = 0
    for file in files:
        if file.content_type not in ("image/png", "image/jpeg", "image/webp", "image/bmp"):
            raise HTTPException(415, f"Unsupported image type: {file.filename}")
        raw = await file.read()
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(413, "Each screenshot must be 15 MB or smaller.")
        try:
            pil = Image.open(io.BytesIO(raw))
            if pil.width * pil.height > 30_000_000:
                raise HTTPException(413, "Screenshot dimensions are too large.")
            pil.load()
            counts, annotated, _ = await run_in_threadpool(recognize_image, pil)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(400, f"Could not read {file.filename}: {exc}") from exc
        for item, count in counts.items():
            aggregate[item] += count
        if annotated_first is None:
            annotated_first = annotated
        uploaded_count += 1

    with LOCK:
        cleanup_sessions()
        session = SESSIONS.get(code)
        if not session or player_id not in session["players"]:
            raise HTTPException(404, "Session or player not found. Rejoin the session.")
        player = session["players"][player_id]
        player["counts"] = aggregate
        player["submitted"] = True
        player["images"] = uploaded_count
        session["last_activity"] = time.time()
        result = calculate_results(session)

    return {"message": f"Processed {uploaded_count} screenshot(s). Your previous submission was replaced.", "your_counts": [{"item": k, "count": v} for k, v in sorted(aggregate.items(), key=lambda kv: kv[0].casefold()) if v], "results": result}


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Gold Collectible Pool</title>
<style>
:root{color-scheme:dark;--bg:#111318;--panel:#1b1f27;--panel2:#242a34;--line:#343c49;--text:#edf1f7;--muted:#a9b2c1;--accent:#e8b84d;--good:#75d69a;--bad:#ff8585}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif}main{max-width:1050px;margin:0 auto;padding:28px 18px 60px}h1{font-size:28px;margin:0 0 5px}h2{font-size:19px;margin:0 0 12px}.sub{color:var(--muted);margin:0 0 24px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}.panel{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;margin:14px 0}.field{display:block;width:100%;padding:11px 12px;border:1px solid var(--line);border-radius:8px;background:#101319;color:var(--text);margin:8px 0 12px}button{border:0;border-radius:8px;background:var(--accent);color:#201a0d;font-weight:700;padding:11px 15px;cursor:pointer}button.secondary{background:var(--panel2);color:var(--text);border:1px solid var(--line)}button:disabled{opacity:.5;cursor:wait}.muted{color:var(--muted)}.hidden{display:none!important}.code{font-size:26px;letter-spacing:4px;font-weight:800;color:var(--accent)}.status{min-height:24px;color:var(--muted);margin-top:10px}.error{color:var(--bad)}.good{color:var(--good)}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}.stat{background:var(--panel2);border-radius:10px;padding:12px}.stat b{display:block;font-size:25px}.table{width:100%;border-collapse:collapse}.table th,.table td{text-align:left;border-bottom:1px solid var(--line);padding:8px 6px}.table th{color:var(--muted);font-weight:600}.scroll{overflow-x:auto}.player{padding:12px;background:var(--panel2);border-radius:9px;margin:8px 0}.player h3{font-size:16px;margin:0 0 5px}.small{font-size:13px}.gold{color:var(--accent)}label{font-weight:600}.filehint{font-size:13px;color:var(--muted)}@media(max-width:600px){main{padding:20px 12px}.code{font-size:21px}}
</style></head><body><main>
<h1>Gold Collectible Pool</h1><p class="sub">Combine Gold collection inventories with your group. Only cataloged collectibles are counted.</p>
<section id="entry" class="grid">
 <div class="panel"><h2>Create a session</h2><label for="createName">Your player name</label><input id="createName" class="field" maxlength="32" placeholder="Player name"><button id="createBtn">Create session</button><div id="createStatus" class="status"></div></div>
 <div class="panel"><h2>Join a session</h2><label for="joinCode">Session code</label><input id="joinCode" class="field" maxlength="8" placeholder="8-character code" autocapitalize="characters"><label for="joinName">Your player name</label><input id="joinName" class="field" maxlength="32" placeholder="Player name"><button id="joinBtn">Join session</button><div id="joinStatus" class="status"></div></div>
</section>
<section id="workspace" class="hidden">
 <div class="panel"><div class="muted small">Share this code with your group</div><div class="code" id="sessionCode"></div><div class="muted small">Session data is temporary and held in memory. It expires after 6 hours without activity or when the server restarts.</div></div>
 <div class="panel"><h2 id="welcome"></h2><label for="screenshots">Upload your inventory screenshot(s)</label><input id="screenshots" class="field" type="file" accept="image/png,image/jpeg,image/webp,image/bmp" multiple><div class="filehint">You can select several screenshots at once. A new submission replaces your previous submission. Avoid overlapping screenshots, or the same item may be counted twice.</div><button id="uploadBtn" style="margin-top:12px">Recognize and submit inventory</button><div id="uploadStatus" class="status"></div><div id="yourCounts" class="small muted"></div></div>
 <div class="panel"><div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap"><h2>Shared collection results</h2><button id="refreshBtn" class="secondary">Refresh results</button></div><div id="stats" class="stats"></div><h2 style="margin-top:22px">Collections ready to combine</h2><div class="scroll"><table class="table"><thead><tr><th>Collection</th><th>Complete packages</th><th>Recipe items</th></tr></thead><tbody id="collections"></tbody></table></div><h2 style="margin-top:22px">Player contributions</h2><div id="contributions"></div><h2 style="margin-top:22px">Combined collectible totals</h2><div class="scroll"><table class="table"><thead><tr><th>Collectible</th><th>Total available</th></tr></thead><tbody id="totals"></tbody></table></div><div id="refreshStatus" class="status"></div></div>
</section>
</main><script>
let state={code:null,playerId:null,playerName:null};
const $=id=>document.getElementById(id);
function msg(id,text,isError=false){$(id).textContent=text;$(id).className='status '+(isError?'error':'');}
async function api(url,options={}){const r=await fetch(url,options);let d={};try{d=await r.json()}catch{}if(!r.ok)throw new Error(d.detail||'Request failed');return d;}
function enter(d){state={code:d.code,playerId:d.player_id,playerName:d.player_name};sessionStorage.setItem('goldCollectibleSession',JSON.stringify(state));$('entry').classList.add('hidden');$('workspace').classList.remove('hidden');$('sessionCode').textContent=d.code;$('welcome').textContent='Inventory submission — '+d.player_name;refresh();}
$('createBtn').onclick=async()=>{try{$('createBtn').disabled=true;const f=new FormData();f.append('name',$('createName').value);enter(await api('/api/sessions',{method:'POST',body:f}));}catch(e){msg('createStatus',e.message,true)}finally{$('createBtn').disabled=false}};
$('joinBtn').onclick=async()=>{try{$('joinBtn').disabled=true;const f=new FormData();f.append('name',$('joinName').value);enter(await api('/api/sessions/'+encodeURIComponent($('joinCode').value.trim().toUpperCase())+'/join',{method:'POST',body:f}));}catch(e){msg('joinStatus',e.message,true)}finally{$('joinBtn').disabled=false}};
$('uploadBtn').onclick=async()=>{const files=$('screenshots').files;if(!files.length){msg('uploadStatus','Choose at least one screenshot.',true);return}try{$('uploadBtn').disabled=true;msg('uploadStatus','Recognizing screenshots. This can take a little while…');const f=new FormData();for(const file of files)f.append('files',file);const d=await api(`/api/sessions/${state.code}/players/${state.playerId}/upload`,{method:'POST',body:f});msg('uploadStatus',d.message+' Recognized '+d.your_counts.reduce((a,x)=>a+x.count,0)+' collectible(s).');$('yourCounts').innerHTML=d.your_counts.length?'<b>Your detected items:</b> '+d.your_counts.map(x=>`${esc(x.item)} × ${x.count}`).join(' · '):'No catalog items recognized in this submission.';render(d.results);}catch(e){msg('uploadStatus',e.message,true)}finally{$('uploadBtn').disabled=false}};
$('refreshBtn').onclick=refresh;
window.addEventListener('DOMContentLoaded',async()=>{try{const saved=sessionStorage.getItem('goldCollectibleSession');if(!saved)return;const s=JSON.parse(saved);if(!s.code||!s.playerId)return;const d=await api('/api/sessions/'+s.code);if(!d.players.some(p=>p.id===s.playerId)){sessionStorage.removeItem('goldCollectibleSession');return;}state=s;$('entry').classList.add('hidden');$('workspace').classList.remove('hidden');$('sessionCode').textContent=s.code;$('welcome').textContent='Inventory submission — '+s.playerName;render(d);}catch{sessionStorage.removeItem('goldCollectibleSession');}});
async function refresh(){if(!state.code)return;try{render(await api('/api/sessions/'+state.code));msg('refreshStatus','Results updated.')}catch(e){msg('refreshStatus',e.message,true)}}
function esc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function render(d){$('stats').innerHTML=`<div class="stat"><span class="muted">Complete packages</span><b>${d.total_packages}</b></div><div class="stat"><span class="muted">Players joined</span><b>${d.players.length}</b></div><div class="stat"><span class="muted">Players submitted</span><b>${d.players.filter(p=>p.submitted).length}</b></div>`;
$('collections').innerHTML=d.collections.map(c=>`<tr><td>${esc(c.name)}</td><td><b>${c.packages}</b></td><td class="muted">${c.items.map(esc).join(' · ')}</td></tr>`).join('');
$('contributions').innerHTML=d.contributions.map(p=>`<div class="player"><h3>${esc(p.name)} ${p.submitted?'':'<span class="muted small">(not submitted)</span>'}</h3>${p.contributions.length?p.contributions.map(x=>`${esc(x.item)} × ${x.count}`).join(' · '):'<span class="muted small">No contribution currently allocated.</span>'}</div>`).join('')||'<span class="muted">No players yet.</span>';
$('totals').innerHTML=d.item_totals.map(x=>`<tr><td>${esc(x.item)}</td><td>${x.count}</td></tr>`).join('')||'<tr><td colspan="2" class="muted">No collectible submissions yet.</td></tr>';
}
</script></body></html>'''
