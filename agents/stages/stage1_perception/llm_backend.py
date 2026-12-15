"""
Local vision-language & System One decision model backend (`llama.cpp` `llama-server`, Vulkan build).
No API key, no cost. The server is started automatically when it is not running.

Primary backend (Decision / System One, `/v1/systemone`):
  A:\\llm\\models\\vllm-d3-mini-Q8_0.gguf  +  mmproj-vllm-d3-mini-BF16.gguf
  Evaluates multiple typed yes/no (`noul`), multiple-choice (`choice`), and ordinal (`score`)
  questions over one or more images in a single forward pass with calibrated probabilities and
  zero generated text tokens.

Automatic fallback (Generative VLM, `/v1/chat/completions`):
  A:\\llm\\models\\Qwen3.5-9B-Q8_0.gguf  +  mmproj-Qwen3.5-9B-F16.gguf
  Used automatically when no decision GGUF is present, when `LLM_BACKEND=chat`, or for
  generative `chat()` / `ask_json()` calls.

Environment overrides:
  LLM_URL (default http://127.0.0.1:8081), LLM_DIR (default A:\\llm),
  LLM_BACKEND (auto | systemone | chat; default auto),
  LLM_DECISION_MODEL, LLM_DECISION_MMPROJ,
  LLM_MODEL, LLM_MMPROJ, LLM_CTX (default 8192), LLM_GPU_LAYERS (default 99),
  LLM_REASONING_BUDGET (default 512), LLM_FLASH_ATTN (default on), LLM_IMAGE_MIN_TOKENS.
"""
import base64
import glob
import json
import math
import os
import re
import subprocess
import time

import requests

URL = os.environ.get("LLM_URL", "http://127.0.0.1:8081")
DIR = os.environ.get("LLM_DIR", r"A:\llm")
CTX = int(os.environ.get("LLM_CTX", "8192"))
NGL = os.environ.get("LLM_GPU_LAYERS", "99")
BACKEND = os.environ.get("LLM_BACKEND", "auto").strip().lower()

DECISION_MODEL = os.environ.get("LLM_DECISION_MODEL", "vllm-d3-mini-Q8_0.gguf")
DECISION_MMPROJ = os.environ.get("LLM_DECISION_MMPROJ", "mmproj-vllm-d3-mini-BF16.gguf")
DECISION_UBATCH = os.environ.get("LLM_DECISION_UBATCH", "4096")

MODEL = os.environ.get("LLM_MODEL", "Qwen3.5-9B-Q8_0.gguf")
MMPROJ = os.environ.get("LLM_MMPROJ", "mmproj-Qwen3.5-9B-F16.gguf")
REASONING_BUDGET = os.environ.get("LLM_REASONING_BUDGET", "512").strip()

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_YES_NO_LEAD_RE = re.compile(r"^\W*(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*)?\W*(yes|no)\b", re.IGNORECASE)
_YES_NO_ANY_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)
_CHOICE_LEAD_RE = re.compile(
    r"^\s*(?:(?:the\s+)?(?:best\s+|correct\s+|final\s+)?(?:answer|option|choice)\s*(?:is|:)\s*)?"
    r"[\*\(\[\s]*([A-Za-z])(?=$|[\*\)\]\.\:\r\n]|\s*[\-\u2013\u2014]\s)",
    re.IGNORECASE,
)
_CHOICE_EXPLICIT_RE = re.compile(
    r"(?:answer|option|choice)\s*(?:is|:)\s*[\*\(\[]*([A-Za-z])(?=$|[\*\)\]\.\:,\s])",
    re.IGNORECASE,
)
_CHOICE_MARKED_RE = re.compile(r"[\*\(]([A-Z])[\*\)]|(?<![A-Za-z])([A-Z])\)")
_CHOICE_TAIL_RE = re.compile(r"(?<![A-Za-z])([A-Z])(?=$|[\.\)\:,])")
_OPTION_LINE_RE = re.compile(r"^\s*([A-Z])\)\s*(.+?)\s*$")

_proc = None
_server_mode = None  # "decision" | "chat" | None


def _strip_thinking(text):
    """Remove any <think>...</think> blocks that were not separated into reasoning_content."""
    s = str(text or "")
    s = _THINK_BLOCK_RE.sub("", s)
    low = s.lower()
    idx = low.find("<think>")
    if idx != -1:
        before = s[:idx].strip()
        s = before if before else s[idx + len("<think>"):]
    return s.strip()


def _parse_yes_no(text):
    """Parse final YES/NO decision from message content -> 1.0 (YES) or 0.0 (NO / unknown)."""
    clean = _strip_thinking(text)
    if not clean:
        return 0.0
    m = _YES_NO_LEAD_RE.match(clean)
    if m:
        return 1.0 if m.group(1).lower() == "yes" else 0.0
    hits = _YES_NO_ANY_RE.findall(clean)
    if hits:
        return 1.0 if hits[-1].lower() == "yes" else 0.0
    return 0.0


def _parse_choice_letter(text, letters):
    """Parse final multiple-choice option letter from message content -> one-hot or uniform distribution."""
    valid_set = {str(l).upper() for l in letters}
    clean = _strip_thinking(text)
    picked = None
    if clean:
        m = _CHOICE_LEAD_RE.match(clean)
        if m and m.group(1).upper() in valid_set:
            picked = m.group(1).upper()
        if picked is None:
            for ch in reversed(_CHOICE_EXPLICIT_RE.findall(clean)):
                if ch.upper() in valid_set:
                    picked = ch.upper()
                    break
        if picked is None:
            for g1, g2 in reversed(_CHOICE_MARKED_RE.findall(clean)):
                ch = (g1 or g2).upper()
                if ch in valid_set:
                    picked = ch
                    break
        if picked is None:
            lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
            tail = lines[-1] if lines else clean
            for ch in reversed(_CHOICE_TAIL_RE.findall(tail)):
                if ch.upper() in valid_set:
                    picked = ch.upper()
                    break
    if picked is not None:
        return {l: (1.0 if str(l).upper() == picked else 0.0) for l in letters}
    return {l: 1.0 / len(letters) for l in letters}


def _find_decision_files():
    """Return (model_path, mmproj_path) for an installed decision GGUF model, or (None, None)."""
    mdir = os.path.join(DIR, "models")
    m_pref = os.path.join(mdir, DECISION_MODEL)
    p_pref = os.path.join(mdir, DECISION_MMPROJ)
    if os.path.exists(m_pref) and os.path.exists(p_pref):
        return m_pref, p_pref
    if not os.path.isdir(mdir):
        return None, None
    # Auto-discover alternative d3 quantizations (e.g. Q4_K_M, nano, Q8_0 mmproj)
    for stem in ("vllm-d3-mini", "vllm-d3-nano", "vllm-d3-lite"):
        models = sorted(glob.glob(os.path.join(mdir, f"{stem}-*.gguf")))
        mmprojs = sorted(glob.glob(os.path.join(mdir, f"mmproj-{stem}-*.gguf")))
        if models and mmprojs:
            return models[0], mmprojs[0]
    return None, None


def has_decision_model():
    """True when a local multimodal decision GGUF + mmproj is available on disk."""
    m, p = _find_decision_files()
    return bool(m and p)


def has_chat_model():
    """True when the generative chat model is on disk and may be used (LLM_LAYOUT_CHAT=0 keeps the model swap out of a run)."""
    return os.environ.get("LLM_LAYOUT_CHAT", "1") != "0" and all(os.path.exists(os.path.join(DIR, "models", f)) for f in (MODEL, MMPROJ))


def _up():
    try:
        return requests.get(URL + "/health", timeout=3).json().get("status") == "ok"
    except Exception:
        return False


def _detect_running_mode():
    """Inspect a running llama-server via /v1/models to determine 'decision' vs 'chat', or None."""
    try:
        r = requests.get(URL + "/v1/models", timeout=3)
        if r.status_code != 200:
            return None
        data = r.json().get("data") or []
        if data:
            arch = data[0].get("architecture") or {}
            out_mod = arch.get("output_modalities") or []
            if "decisions" in out_mod:
                return "decision"
            return "chat"
    except Exception:
        pass
    return None


def is_decision_mode():
    """True when typed probes should use `/v1/systemone` (decision model) rather than chat logprobs."""
    if BACKEND == "chat":
        return False
    if BACKEND == "systemone":
        return True
    if _server_mode is not None:
        return _server_mode == "decision"
    return has_decision_model()


def can_batch_decisions():
    """True when decision mode is active AND single-question helpers are not monkeypatched by unit tests."""
    return bool(
        is_decision_mode()
        and getattr(choice_probabilities, "__module__", "") == __name__
        and getattr(yes_probability, "__module__", "") == __name__
    )


def _resolve_mode(mode=None):
    if mode in ("decision", "chat"):
        return mode
    if BACKEND == "chat":
        return "chat"
    if BACKEND == "systemone":
        return "decision" if has_decision_model() else "chat"
    return "decision" if has_decision_model() else "chat"


def ensure_server(timeout=240, mode=None):
    """Start llama-server if it is not answering (or restart it if the wrong mode is loaded).
    `mode`: None (auto: prefer decision model when installed, else chat fallback), 'decision', or 'chat'.
    Returns True when the requested server is ready."""
    global _proc, _server_mode
    want = _resolve_mode(mode)
    if _up():
        running = _detect_running_mode() or _server_mode or want
        if mode is None or running == want:
            _server_mode = running
            return True
        # Explicit mode requested and a different model type is currently loaded: swap cleanly
        stop_server()
        time.sleep(0.5)

    exe = os.path.join(DIR, "llama.cpp", "llama-server.exe")
    if not os.path.exists(exe):
        return False

    if want == "decision":
        model, mmproj = _find_decision_files()
        if not (model and mmproj):
            if mode == "decision":
                return False
            want = "chat"

    port = URL.rsplit(":", 1)[1]
    if want == "decision":
        cmd = [
            exe, "-m", model, "--mmproj", mmproj,
            "-c", str(CTX), "-b", str(DECISION_UBATCH), "-ub", str(DECISION_UBATCH),
            "-cram", "0", "-ngl", NGL, "--port", port, "--host", "127.0.0.1",
            "-np", "1", "--no-webui",
        ]
    else:
        model, mmproj = os.path.join(DIR, "models", MODEL), os.path.join(DIR, "models", MMPROJ)
        if not (os.path.exists(model) and os.path.exists(mmproj)):
            return False
        cmd = [
            exe, "-m", model, "--mmproj", mmproj,
            "-c", str(CTX), "-ngl", NGL, "--port", port, "--host", "127.0.0.1",
            "-np", "1", "--no-webui", "--jinja", "--reasoning-format", "auto",
        ]
        if REASONING_BUDGET:
            cmd += ["--reasoning-budget", REASONING_BUDGET]
        img_min = os.environ.get("LLM_IMAGE_MIN_TOKENS", "").strip()
        if img_min:
            cmd += ["--image-min-tokens", img_min]

    fa = os.environ.get("LLM_FLASH_ATTN", "on").strip()
    if fa:
        cmd += ["-fa", fa]

    with open(os.path.join(DIR, "llama-server.log"), "ab") as log:
        _proc = subprocess.Popen(
            cmd, stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _up():
            _server_mode = _detect_running_mode() or want
            return True
        if _proc.poll() is not None:
            return False
        time.sleep(1.0)
    return False


def stop_server():
    """Stop the model server (also one started by an earlier process) to free RAM and VRAM."""
    global _proc, _server_mode
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
    _proc = None
    _server_mode = None
    subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)


def _encode_images(images):
    return ["data:image/jpeg;base64," + base64.b64encode(im).decode("ascii") for im in (images or [])]


def _build_content(prompt, images=None):
    """Put images before text so llama-server can reuse the image KV prefix across sequential questions."""
    content = [{"type": "image_url", "image_url": {"url": u}} for u in _encode_images(images)]
    content.append({"type": "text", "text": prompt})
    return content


def _parse_prompt_to_criteria(prompt, letters):
    """Split a legacy 'stem\\nA) desc\\nB) desc' multiple-choice prompt into (instructions, {letter: desc})."""
    valid = {str(l).upper() for l in letters}
    stem_lines = []
    criteria = {}
    for ln in str(prompt or "").splitlines():
        m = _OPTION_LINE_RE.match(ln)
        if m and m.group(1).upper() in valid:
            criteria[m.group(1).upper()] = m.group(2).strip()
        else:
            stem_lines.append(ln)
    if len(criteria) < 2:
        criteria = {str(l).upper(): str(l).upper() for l in letters}
    for l in letters:
        lu = str(l).upper()
        criteria.setdefault(lu, lu)
    return " ".join(s.strip() for s in stem_lines if s.strip()) or str(prompt), criteria


def _decide_via_chat_fallback(questions, images=None, state=None, timeout=180):
    """Fallback implementation of `decide()` using Qwen3.5 `think=False` 1-token logprobs."""
    prefix = (str(state).strip() + " ") if state else ""
    out = {}
    for qid, q in questions.items():
        qtype = q.get("type", "noul")
        inst = prefix + str(q.get("instructions") or "")
        if qtype == "noul":
            p = _yes_probability_chat(inst + " Answer YES or NO.", images=images, timeout=timeout, think=False)
            out[qid] = float(p)
        elif qtype == "choice":
            crit = q.get("criteria") or {}
            keys = list(crit.keys())
            letters = [chr(ord("A") + i) for i in range(len(keys))]
            opts = "\n".join(f"{let}) {crit[k]}" for let, k in zip(letters, keys))
            lp = _choice_probabilities_chat(inst + "\n" + opts, images=images, letters="".join(letters),
                                            timeout=timeout, think=False)
            out[qid] = {k: float(lp.get(let, 0.0)) for k, let in zip(keys, letters)}
        elif qtype == "score":
            levels = list(q.get("criteria") or [])
            letters = [chr(ord("A") + i) for i in range(len(levels))]
            opts = "\n".join(f"{let}) {desc}" for let, desc in zip(letters, levels))
            lp = _choice_probabilities_chat(inst + "\n" + opts, images=images, letters="".join(letters),
                                            timeout=timeout, think=False)
            probs = {str(i): float(lp.get(let, 0.0)) for i, let in enumerate(letters)}
            sc = sum(i * probs[str(i)] for i in range(len(levels)))
            out[qid] = {"score": sc, "probabilities": probs}
    return out


def decide(questions, images=None, state=None, timeout=120):
    """Evaluate a dict of typed questions (`noul`, `choice`, `score`) over `images` in ONE forward pass.

    Uses `/v1/systemone` when a decision model (`vllm-d3-mini`) is available, automatically falling
    back to `Qwen3.5` fast `think=False` 1-token logprobs when no decision model is available or on error.

    Returns:
      - for `type='noul'`: float probability of YES (0..1)
      - for `type='choice'`: {option_key: float probability}
      - for `type='score'`: {'score': float, 'probabilities': {str(level): float}}
    """
    if not questions:
        return {}
    if is_decision_mode():
        if ensure_server(mode="decision") and _server_mode == "decision":
            body = {
                "state": state if state is not None else "Front dashcam image(s) from the ego vehicle.",
                "questions": questions,
            }
            if images:
                body["images"] = _encode_images(images)
            try:
                r = requests.post(URL + "/v1/systemone", json=body, timeout=timeout)
                if r.status_code == 200:
                    answers = r.json().get("answers") or {}
                    out = {}
                    for qid, q in questions.items():
                        ans = answers.get(qid) or {}
                        qtype = q.get("type", "noul")
                        if qtype == "noul":
                            out[qid] = float(ans.get("noul", 0.0))
                        elif qtype == "choice":
                            crit = q.get("criteria") or {}
                            probs = ans.get("probabilities") or {}
                            if probs:
                                tot = sum(float(probs.get(k, 0.0)) for k in crit)
                                if tot > 0:
                                    out[qid] = {k: float(probs.get(k, 0.0)) / tot for k in crit}
                                else:
                                    out[qid] = {k: 1.0 / max(len(crit), 1) for k in crit}
                            else:
                                out[qid] = {k: 1.0 / max(len(crit), 1) for k in crit}
                        elif qtype == "score":
                            out[qid] = {
                                "score": float(ans.get("score", 0.0)),
                                "probabilities": {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()},
                            }
                    return out
            except Exception:
                pass
    # Graceful fallback to Qwen3.5 chat/logprobs
    return _decide_via_chat_fallback(questions, images=images, state=state, timeout=timeout)


def chat(prompt, images=None, json_mode=True, max_tokens=1500, temperature=0.1, timeout=1800, think=False, schema=None):
    """One generative chat call (Qwen3.5 fallback). images: list of JPEG bytes; schema: JSON schema the reply must follow.
    Returns the reply text."""
    if not ensure_server(mode="chat"):
        raise RuntimeError("the local chat model server could not be started (is A:\\llm complete?)")
    content = _build_content(prompt, images)
    eff_max = max(int(max_tokens), 1536) if think else int(max_tokens)
    body = {
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": eff_max,
        "chat_template_kwargs": {"enable_thinking": bool(think)},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object", **({"schema": schema} if schema else {})}
    r = requests.post(URL + "/v1/chat/completions", json=body, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError("model server error %s: %s" % (r.status_code, r.text[:300]))
    return _strip_thinking(r.json()["choices"][0]["message"].get("content") or "")


def _yes_probability_chat(prompt, images=None, timeout=300, think=False):
    if not ensure_server(mode="chat"):
        raise RuntimeError("the local model server could not be started")
    content = _build_content(prompt, images)
    if think:
        body = {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        r = requests.post(URL + "/v1/chat/completions", json=body, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError("model server error %s: %s" % (r.status_code, r.text[:200]))
        return _parse_yes_no(r.json()["choices"][0]["message"].get("content") or "")
    body = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 10,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(URL + "/v1/chat/completions", json=body, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError("model server error %s: %s" % (r.status_code, r.text[:200]))
    top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    py = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower().startswith("y"))
    pn = sum(math.exp(t["logprob"]) for t in top if t["token"].strip().lower().startswith("n"))
    return py / (py + pn) if (py + pn) > 0 else 0.0


def yes_probability(prompt, images=None, timeout=300, think=False):
    """Probability that the model answers YES to a yes/no question.
    In decision mode (when think=False), routes through `/v1/systemone`.
    Otherwise uses `/v1/chat/completions` first-token log-probabilities (or CoT when think=True)."""
    if not think and is_decision_mode():
        res = decide({"q": {"type": "noul", "instructions": prompt}}, images=images, timeout=timeout)
        return float(res.get("q", 0.0))
    return _yes_probability_chat(prompt, images=images, timeout=timeout, think=think)


def _choice_probabilities_chat(prompt, images, letters, timeout=300, think=False):
    if not ensure_server(mode="chat"):
        raise RuntimeError("the local model server could not be started")
    content = _build_content(prompt + "\nAnswer with the letter only.", images)
    if think:
        body = {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        r = requests.post(URL + "/v1/chat/completions", json=body, timeout=timeout)
        if r.status_code != 200:
            raise RuntimeError("model server error %s: %s" % (r.status_code, r.text[:200]))
        return _parse_choice_letter(r.json()["choices"][0]["message"].get("content") or "", letters)
    body = {
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = requests.post(URL + "/v1/chat/completions", json=body, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError("model server error %s: %s" % (r.status_code, r.text[:200]))
    top = r.json()["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    p = {l: 0.0 for l in letters}
    for t in top:
        tok = t["token"].strip().upper().rstrip(")").rstrip(".")
        if tok in p:
            p[tok] += math.exp(t["logprob"])
    tot = sum(p.values())
    return {l: (v / tot if tot > 0 else 1.0 / len(letters)) for l, v in p.items()}


def choice_probabilities(prompt, images, letters, timeout=300, think=False):
    """Multiple-choice question: the prompt lists the options as 'A) ...', 'B) ...'.
    In decision mode (when think=False), routes through `/v1/systemone`.
    Otherwise uses `/v1/chat/completions` first-token log-probabilities (or CoT when think=True)."""
    if not think and is_decision_mode():
        inst, criteria = _parse_prompt_to_criteria(prompt, letters)
        res = decide({"q": {"type": "choice", "instructions": inst, "criteria": criteria}}, images=images, timeout=timeout)
        probs = res.get("q") or {}
        return {l: float(probs.get(str(l).upper(), 1.0 / len(letters))) for l in letters}
    return _choice_probabilities_chat(prompt, images, letters, timeout=timeout, think=think)


def extract_json(text):
    clean = _strip_thinking(text)
    m = re.search(r"\{.*\}", clean, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


def ask_json(prompt, images=None, check=None, retries=3, log=None, think=False, **kw):
    """Ask for a JSON object. `check(obj)` returns (clean_obj, error). After `retries` failed attempts returns
    (None, last_error) so that the caller can use a deterministic fallback."""
    err = "no attempt"
    for attempt in range(1, retries + 1):
        try:
            text = chat(prompt if attempt == 1 else prompt + "\n\nYour previous answer was rejected: " + err +
                        "\nAnswer again with ONLY the JSON object.", images=images, think=think, **kw)
        except Exception as e:
            err = "LLM call failed: %s" % e
            if log:
                log(err)
            time.sleep(3)
            continue
        obj = extract_json(text)
        if obj is None:
            err = "reply is not valid JSON"
        elif check is not None:
            clean, err2 = check(obj)
            if clean is not None and not err2:
                return clean, None
            err = err2 or "rejected"
        else:
            return obj, None
        if log:
            log("attempt %d rejected: %s" % (attempt, err))
    return None, err
