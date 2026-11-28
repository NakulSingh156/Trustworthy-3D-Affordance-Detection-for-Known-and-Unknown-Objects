"""The LLM front end: render an object, ask a vision LLM what it is and what it affords.

Two backends, chosen with one spec string:
    ollama:<model>   a local open-source vision model served by Ollama on this Mac
                     (e.g. ollama:qwen2.5vl:7b, ollama:gemma3:4b) — free, no quota
    gemini:<model>   Google Gemini over the API (needs GEMINI_API_KEY; the free
                     tier allows only 20 requests per model per day)
Only Python's standard library is used for the calls. API keys come from the
environment and are never written to disk or logs. Every response is cached as
JSON next to the rendered image, per model, so an object is asked once per model
and every later run (and the report) uses the same answer.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

API = "https://generativelanguage.googleapis.com/v1beta"
PROMPT = (
    "You are inspecting a 3D point-cloud rendering of one object, shown from four views "
    "(front, side, top, and a three-quarter view; darker = closer). "
    "Identify the most likely object type, then list physical actions a robot could "
    "plausibly perform with specific parts. Be conservative: do not invent functions "
    "that the geometry does not support. Return only JSON with this schema: "
    '{"object_type":"short name","summary":"brief visual rationale",'
    '"affordances":[{"action":"short verb phrase","rationale":"part and reason"}]}. '
    "Give at most 6 distinct actions. The 18-action model vocabulary is: grasp, contain, "
    "lift, open, lay on, sit on, support, wrap grasp, pour, move, display, push, pull, "
    "listen, wear, press, cut, stab. You may suggest other actions too; do not force-fit them."
)
# "free": the same request WITHOUT our vocabulary — the LLM must use its own words,
# which is what tests the mapping and the open-vocabulary scoring for real.
PROMPT_FREE = PROMPT.split(" The 18-action model vocabulary")[0]
PROMPTS = {"vocab": PROMPT, "free": PROMPT_FREE}


def render_preview(xyz: np.ndarray, path: Path, resolution: int = 400) -> None:
    """Render v2 (19 Nov 2026): four depth-shaded views in one PNG — front, side, top and a
    three-quarter view (azimuth 45°, elevation 30°). Up is y. Pass DENSE points (2,048+):
    the picture is for the LLM only; the 3D models still score 1,024 points."""
    def rot(az, el):
        a, e = np.radians(az), np.radians(el)
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        return rx @ ry
    views = [("FRONT", rot(0, 0)), ("SIDE", rot(90, 0)), ("TOP", rot(0, 90)), ("3/4 VIEW", rot(45, 30))]
    canvas = Image.new("RGB", (resolution * 2, resolution * 2), "white")
    draw = ImageDraw.Draw(canvas)
    r = 2 if len(xyz) >= 3000 else 3
    for vi, (title, R) in enumerate(views):
        q = xyz @ R.T                                   # camera looks along -z; larger z = nearer
        ox, oy = (vi % 2) * resolution, (vi // 2) * resolution
        pad, size = 30, resolution - 60
        px = np.clip((ox + pad + (q[:, 0] + 1.05) / 2.1 * size).astype(int), ox + pad, ox + pad + size - 1)
        py = np.clip((oy + pad + (1 - (q[:, 1] + 1.05) / 2.1) * size).astype(int), oy + pad, oy + pad + size - 1)
        d = q[:, 2]
        near = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        for i in np.argsort(d):                         # far first, near drawn on top
            shade = int(200 - 160 * near[i])            # near = dark
            draw.ellipse((px[i] - r, py[i] - r, px[i] + r, py[i] + r), fill=(shade, shade, shade))
        draw.text((ox + 10, oy + 8), title, fill=(20, 20, 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def _get(url: str, key: str) -> dict:
    req = urllib.request.Request(url, headers={"x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def list_models(key: str) -> list[str]:
    """Gemini models this key can call with generateContent."""
    out, token = [], ""
    while True:
        data = _get(f"{API}/models?pageSize=200" + (f"&pageToken={token}" if token else ""), key)
        out += [m["name"].split("/", 1)[1] for m in data.get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", [])]
        token = data.get("nextPageToken", "")
        if not token:
            return out


def choose_model(key: str, wanted: str | None) -> str:
    """Use `wanted` if this key offers it; otherwise the newest stable 'flash' model."""
    available = list_models(key)
    if wanted and wanted in available:
        return wanted
    flash = [m for m in available if re.fullmatch(r"gemini-[\d.]+-flash", m)]
    if not flash:
        flash = [m for m in available if "flash" in m and "gemini" in m and "lite" not in m and "image" not in m]
    if not flash:
        raise RuntimeError(f"no Gemini flash model available to this key; models: {available[:20]}")
    best = sorted(flash, key=lambda m: [int(x) if x.isdigit() else 0 for x in re.findall(r"\d+", m)])[-1]
    if wanted:
        print(f"[llm] '{wanted}' is not offered to this key; using '{best}'")
    return best


def ask(image_path: Path, model: str, key: str, retries: int = 6, prompt: str = PROMPT) -> tuple[str, dict]:
    payload = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image_path.read_bytes()).decode()}},
        {"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}}
    req = urllib.request.Request(f"{API}/models/{model}:generateContent", data=json.dumps(payload).encode(),
                                 method="POST", headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")
            if e.code in (429, 500, 503) and attempt < retries:      # busy / rate-limited: back off
                time.sleep(15 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini API HTTP {e.code}: {detail[:800]}") from e
        except (TimeoutError, urllib.error.URLError) as e:            # slow model or network blip
            if attempt < retries:
                time.sleep(15 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini API unreachable after {retries + 1} attempts: {e}") from e
    raw = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    return raw, _parse(raw)


OLLAMA = "http://localhost:11434"


def _parse(raw: str) -> dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not m:
            raise RuntimeError(f"LLM did not return JSON: {raw[:500]}")
        parsed = json.loads(m.group(0))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("affordances"), list):
        raise RuntimeError(f"LLM JSON has no 'affordances' list: {raw[:300]}")
    return parsed


def ask_ollama(image_path: Path, model: str, retries: int = 4, prompt: str = PROMPT) -> tuple[str, dict]:
    """One request to a local Ollama vision model (temperature 0.2, seed 0, JSON mode).
    For some images Ollama answers HTTP 500 after ~8 s (the JSON-constrained generation fails);
    the same seed fails the same way, so each retry uses the next seed. The seed used is returned
    inside the parsed answer as '_seed' so the record says which attempt succeeded."""
    img = base64.b64encode(image_path.read_bytes()).decode()
    last = None
    for attempt in range(retries + 1):
        body = {"model": model, "stream": False, "format": "json",
                "options": {"temperature": 0.2, "seed": attempt},
                "messages": [{"role": "user", "content": prompt, "images": [img]}]}
        req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                raw = json.loads(r.read())["message"]["content"]
            parsed = _parse(raw)
            parsed["_seed"] = attempt
            return raw, parsed
        except Exception as e:          # malformed JSON or a server error: wait, ask again with a new seed
            last = e
            time.sleep(5)
    raise RuntimeError(f"Ollama {model} failed after {retries + 1} seeds: {last}")


class LLM:
    """`LLM("ollama:qwen2.5vl:7b")` or `LLM("gemini:gemini-3.8-flash")`."""

    def __init__(self, spec: str, prompt: str = "vocab") -> None:
        backend, _, model = spec.partition(":")
        self.prompt_name, self.prompt = prompt, PROMPTS[prompt]
        if backend not in ("ollama", "gemini") or not model:
            raise ValueError("LLM spec must be 'ollama:<model>' or 'gemini:<model>'")
        self.backend, self.model = backend, model
        if backend == "gemini":
            self.key = api_key()
            if not self.key:
                raise RuntimeError("GEMINI_API_KEY is not set")
            self.model = choose_model(self.key, model)
        self.name = f"{self.model} ({'Ollama, local' if backend == 'ollama' else 'Gemini API'})"
        self.slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", self.model) + ("" if prompt == "vocab" else f"__{prompt}")

    def ask(self, image_path: Path) -> tuple[str, dict]:
        if self.backend == "ollama":
            return ask_ollama(image_path, self.model, prompt=self.prompt)
        return ask(image_path, self.model, self.key, prompt=self.prompt)


def cached_ask(xyz: np.ndarray, cache_dir: Path, name: str, llm: "LLM | None") -> dict | None:
    """Cached answer of `llm` for object `name` (cache_dir/<model>/<name>.json); asks if missing.
    `xyz` is only rendered for the LLM — pass the densest points available."""
    if llm is None:
        return None
    d = cache_dir / llm.slug
    js, png = d / f"{name}.json", d / f"{name}.png"
    if js.exists():
        return json.loads(js.read_text())
    render_preview(xyz, png)
    t = time.time()
    raw, parsed = llm.ask(png)
    rec = {"llm_model": llm.name, "render": "v2 (dense points, front/side/top/3-4 view)",
           "preview_points": int(len(xyz)), "prompt_variant": llm.prompt_name, "prompt": llm.prompt, "raw": raw, "response": parsed,
           "seconds": round(time.time() - t, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    d.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(rec, indent=2))
    return rec


def api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or None
