#!/usr/bin/env python3
"""Score a served model's prompt arm over HTTP, and grade it like every other run.

Photon only carries native skills for Moondream. Every other roster model is
measured through a prompt we write and parse ourselves, which is arm A of the
ablation and, for a model that ships no skill, is the measurement itself.

    python3 ops/run_vllm_accuracy.py --base SERVER_URL/v1 \\
        --served-name gemma4-12b --out run.json --tasks point,detect,query,ocr

The grading is imported from the transformers runner rather than copied, so a
verdict means the same thing on every serving path.

Contract:
    stdout  one line per example, then a JSON object
    exit 0  finished
    exit 2  the server never answered, or the corpus is unreadable
"""
from __future__ import annotations
import collections
import argparse, asyncio, base64, importlib.util, io, json, pathlib, re, sys, time

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import _paths  # noqa: F401,E402  (it puts every package on sys.path)
import message_order as MSG                                       # noqa: E402
import phase_prompt as PHASE_PROMPT                               # noqa: E402
import sample_manifest as SAMPLE                                  # noqa: E402
import server_freshness as SF                                     # noqa: E402
from graders._shared import declared_space                         # noqa: E402

RETRYABLE_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


def retryable_http_status(status: int) -> bool:
    """Whether an admission/transport response may be retried unchanged."""
    return status in RETRYABLE_HTTP_STATUSES


# Split the output limit so reasoning cannot consume the answer budget.
# P is the measured prompt tokens, W the model window, and R the task's answer limit.
# Send max_tokens=R+T and thinking_token_budget=T, where T=min(4096, W-P-R).
# Both bounds are needed: the first fits the window; the second reserves R tokens
# for the answer. Image token cost must be measured per model and request.
THINKING_ALLOWANCE_CAP = 4_096

# Refuse records with too little room for useful reasoning, and count the
# refusal in the denominator.
MIN_THINKING_ALLOWANCE = 1_024


def engine_root(base: str) -> str:
    """The server's own address, from the OpenAI base that ends in /v1.

    /tokenize is not an OpenAI route. The engine serves it at the root, so the
    base has to lose its last segment before the call. Asking for /v1/tokenize
    returns 404 and every record would fall back to the flat ceiling.
    """
    trimmed = base.rstrip("/")
    return trimmed[:-3].rstrip("/") if trimmed.endswith("/v1") else trimmed


async def prompt_token_count(session, base, model, prompt, b64):
    """Count the whole prompt with the engine's own tokenizer, and read its window.

    The count includes the expanded image tokens, so it is the number the
    scheduler will see rather than a text-only estimate. The window arrives in
    the same response, which means both halves of the arithmetic are read once
    and cannot disagree with each other.

    The payload is built by the same ops/message_order.py call that builds the
    request, so what is counted is what is sent.

    Returns (prompt_tokens, window, error). A failure returns an error string
    and never raises. A probe that fails costs one record its split ceiling and
    must never cost the run.
    """
    body = {"model": model,
            "messages": [{"role": "user",
                          "content": MSG.user_content(prompt, b64, "image/png")}]}
    try:
        async with session.post(f"{engine_root(base)}/tokenize", json=body) as r:
            if r.status != 200:
                return None, None, f"/tokenize answered HTTP {r.status}"
            payload = await r.json()
    except Exception as exc:
        return None, None, f"/tokenize did not answer: {type(exc).__name__}"
    count, window = payload.get("count"), payload.get("max_model_len")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        return None, None, "/tokenize returned no usable count"
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        return None, None, "/tokenize returned no usable max_model_len"
    return count, window, None


async def thinking_budget_supported(session, base, model):
    """Whether this engine understands thinking_token_budget, proved not assumed.

    An OpenAI-compatible server accepts unknown top-level fields and ignores
    them. So sending the budget to an engine that predates the field looks
    exactly like sending it to an engine that honours it, and the run would
    report a bound that never existed.

    An invalid value separates the two. An engine that knows the field validates
    it and answers 400. An engine that does not know it ignores the field and
    answers 200. Minus two is invalid everywhere the field exists, because the
    validator takes a non-negative integer or minus one for unlimited. The probe
    asks for one token, so it costs nothing if some future engine accepts it.
    """
    body = {"model": model, "max_tokens": 1, "thinking_token_budget": -2,
            "messages": [{"role": "user", "content": "probe"}]}
    try:
        async with session.post(f"{base.rstrip('/')}/chat/completions",
                                json=body) as r:
            await r.read()
            return r.status == 400, None
    except Exception as exc:
        return False, f"the probe did not answer: {type(exc).__name__}"


def split_ceiling(answer_ceiling, declared, reasoning_on, window, prompt_tokens,
                  probe_error=None):
    """What this one request may write, what it may think for, and the arithmetic.

    Returns (max_tokens, thinking_allowance, allowance). `max_tokens` is None
    when the record must be refused. `allowance` is the block that lets a reader
    reconstruct why the request got the ceiling it got.

    THE OFF ARM IS UNTOUCHED. With reasoning off there is no thinking to bound,
    so the ceiling stays the number the task table or the command line already
    gave, no budget is sent, and no block is written. An empty block would read
    as a measurement that never happened. ops/test_thinking_split_ceiling.py
    asserts this rather than trusting it.

    THE ON ARM IS SPLIT. R is the answer's own ceiling. T is the smaller of the
    fixed allowance and the room the window has left once the prompt and the
    answer are taken out of it. M is R plus T.

    A FAILED PROBE FALLS BACK RATHER THAN REFUSING. When /tokenize did not
    answer there is no P, so there is no arithmetic to do. The request goes at
    the declared ceiling, which is what it would have had anyway, and the block
    records that the split did not run on this record.
    """
    if not reasoning_on:
        return declared, None, None
    if probe_error is not None or window is None or prompt_tokens is None:
        return declared, None, {
            "declared": declared,
            "answer_ceiling": answer_ceiling,
            "effective_ceiling": declared,
            "split": False,
            "why": probe_error or "the prompt was never counted",
            "source": "the preflight count failed, so this record kept the flat ceiling",
        }
    room = window - prompt_tokens
    thinking = min(THINKING_ALLOWANCE_CAP, room - answer_ceiling)
    allowance = {
        "window": window,
        "input_tokens": prompt_tokens,
        "room_after_input": room,
        "declared": declared,
        "answer_ceiling": answer_ceiling,
        "thinking_allowance": thinking,
        "effective_ceiling": answer_ceiling + thinking,
        "honoured": True,
        "split": True,
        "source": ("input_tokens and window from one POST /tokenize on this exact "
                   "payload; answer_ceiling from ops/ceilings.py BASE; "
                   f"thinking_allowance = min({THINKING_ALLOWANCE_CAP}, "
                   "window - input_tokens - answer_ceiling); "
                   "effective_ceiling = answer_ceiling + thinking_allowance"),
    }
    if thinking < 0:
        allowance.update(effective_ceiling=None, honoured=False, runnable=False,
                         why=(f"the prompt is {prompt_tokens} tokens and the answer "
                              f"needs {answer_ceiling}, which is more than the "
                              f"{window} token window holds"))
        return None, None, allowance
    if thinking < MIN_THINKING_ALLOWANCE:
        allowance.update(effective_ceiling=None, honoured=False, runnable=False,
                         why=(f"the window leaves {thinking} tokens for reasoning, "
                              f"below the {MIN_THINKING_ALLOWANCE} token floor, so "
                              "this record would measure the window rather than "
                              "the model"))
        return None, None, allowance
    allowance["runnable"] = True
    return allowance["effective_ceiling"], thinking, allowance


def load_graders():
    spec = importlib.util.spec_from_file_location("mdrun", _paths.module_path("run_moondream_tasks"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def ask(session, base, model, prompt, b64, max_tokens, thinking,
              response_format=None, thinking_budget=None):
    """One call. `thinking` decides whether the model reasons before answering.

    A hybrid reasoning model left on its default spends the whole budget
    thinking and never reaches the answer. Qwen3.6-35B-A3B did exactly that on
    a prompt that asked only to echo one JSON literal: the reply stopped at the
    768 token ceiling with finish_reason=length, mid-sentence. With thinking
    off the same prompt answered in 22 characters.

    So the arm is a recorded parameter rather than a default, and it is stamped
    on every record beside the answer it produced.
    """
    # Keep the documented image/text order. These grounding prompts share too
    # little text for a vLLM prefix-cache block under either order.
    body = {"model": model, "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)},
            "messages": [{"role": "user",
                          "content": MSG.user_content(prompt, b64, "image/png")}]}
    # The schema limits valid outputs; comparing this cell with free decoding
    # measures the effect of that limit.
    if response_format is not None:
        body["response_format"] = response_format
    # vLLM needs a reasoning parser and the V1 runner for this budget.
    # Do not enable repetition detection: it can stop reasoning before the budget does.
    if thinking_budget is not None:
        body["thinking_token_budget"] = thinking_budget
    # Retry transport errors per record. A persistent error becomes that
    # record's verdict; it must not discard the rest of the batch.
    # Stream to separate submit-to-first-token (queue plus prefill) from
    # first-to-last-token (generation) time.
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    last = None
    for attempt in (1, 2, 3):
        try:
            t_submit = time.perf_counter()
            t_first = None
            parts, finish, usage = [], None, {}
            rparts = []          # the reasoning trace, kept but never graded
            t_first_content = None
            async with session.post(f"{base.rstrip('/')}/chat/completions",
                                    json=body) as r:
                if r.status != 200:
                    detail = f"HTTP {r.status}: {(await r.text())[:160]}"
                    if retryable_http_status(r.status) and attempt < 3:
                        last = detail
                        await asyncio.sleep(2 * attempt)
                        continue
                    return None, detail, None, None, None
                async for raw in r.content:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        ev = json.loads(payload)
                    except ValueError:
                        continue
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        delta = ch.get("delta") or {}
                        # Grade only content; keep the reasoning trace separately.
                        # vLLM may use either `reasoning` or `reasoning_content`.
                        rpiece = delta.get("reasoning_content") or delta.get("reasoning")
                        if rpiece:
                            if t_first is None:
                                t_first = time.perf_counter()
                            rparts.append(rpiece)
                        piece = delta.get("content")
                        if piece:
                            # Reasoning tokens count as generation, not queue wait.
                            if t_first is None:
                                t_first = time.perf_counter()
                            if t_first_content is None:
                                t_first_content = time.perf_counter()
                            parts.append(piece)
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
            t_end = time.perf_counter()
            timing = {
                "queued_and_prefill_ms": round(((t_first or t_end) - t_submit) * 1000, 1),
                "generate_ms": round((t_end - (t_first or t_end)) * 1000, 1),
                "total_ms": round((t_end - t_submit) * 1000, 1),
                # Completion tokens include reasoning and provide a check on
                # the separately recorded reasoning character count.
                "completion_tokens": usage.get("completion_tokens"),
                "prompt_tokens": usage.get("prompt_tokens"),
                # How much of the generation was spent before the answer began.
                "reasoning_ms": (round((t_first_content - t_first) * 1000, 1)
                                 if (t_first and t_first_content) else None),
            }
            return "".join(parts), None, finish, timing, "".join(rparts)
        except Exception as exc:                       # transport, not the model
            last = f"{type(exc).__name__}: {exc}"
            if attempt == 3:
                return None, f"the server did not answer after 3 tries: {last}", None, None, None
            await asyncio.sleep(2 * attempt)


# Probe coordinate space with an 800x400 frame and a dot at (25%, 75%).
# The expected pairs differ for 0-1, 0-100, 0-1000 and pixel coordinates.
# The off-diagonal dot also distinguishes axis order. Real answers can fit
# several spaces, so they cannot safely determine the convention.
CAL_W, CAL_H = 800, 400
CAL_X, CAL_Y = 0.25, 0.75
CAL_SPACES = {"0-1": (0.25, 0.75), "0-100": (25.0, 75.0),
              "0-1000": (250.0, 750.0), "pixels": (200.0, 300.0)}


def calibration_frame_b64():
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (CAL_W, CAL_H), (245, 245, 245))
    d = ImageDraw.Draw(im)
    cx, cy = int(CAL_X * CAL_W), int(CAL_Y * CAL_H)
    d.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=(220, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


async def measure_convention(session, base, served_name, max_tokens, thinking, MD):
    """Return (convention, axis_order, evidence). None when the probe does not settle.

    Axis order is measured for the same reason the scale is. Gemma 4 answers the
    calibration frame with [758, 252] where the dot is at 25 percent across and
    75 percent down: the numbers are right and the order is reversed, because the
    family writes a position row first, as PaliGemma's location tokens did. Read
    as x then y that lands three quarters of the way across a frame where the dot
    is a quarter of the way across, and every coordinate score collapses with
    nothing in the record to say why.

    The dot sits off both centre lines so a reversed pair can never be mistaken
    for a correct one.
    """
    text, err, *_ = await ask(
        session, base, served_name,
        "Point to the centre of the red circle. Answer with JSON only.",
        calibration_frame_b64(), max_tokens, thinking)
    if err or not text:
        return None, None, {"ok": False, "why": err or "no text returned"}
    ok, pts, note = MD.MD.extract_json_points(text)
    if not ok or not pts:
        return None, None, {"ok": False, "why": f"the probe answer did not parse: {note}",
                            "raw": (text or "")[:200]}
    a0, a1 = pts[0]

    def rel(p, q, e):
        return max(abs(p - e[0]) / max(abs(e[0]), 1e-9),
                   abs(q - e[1]) / max(abs(e[1]), 1e-9))

    # Every space, in both axis orders. The frame makes all eight distinct.
    scored = sorted(
        [(rel(a0, a1, e), name, "xy") for name, e in CAL_SPACES.items()] +
        [(rel(a1, a0, e), name, "yx") for name, e in CAL_SPACES.items()])
    err_rel, best, order = scored[0]
    ev = {"ok": True, "answered": [a0, a1], "raw": (text or "")[:200],
          "expected": CAL_SPACES[best], "axis_order": order,
          "relative_error": round(err_rel, 4),
          "runner_up": f"{scored[1][1]}/{scored[1][2]}",
          "runner_up_error": round(scored[1][0], 4),
          "frame": [CAL_W, CAL_H], "dot_at_pct": [CAL_X * 100, CAL_Y * 100]}
    # 10 percent is loose enough for a model that points near the dot rather than
    # exactly at it, and far tighter than the gap between any two candidates here.
    if err_rel > 0.10:
        ev["ok"] = False
        ev["why"] = (f"the nearest candidate {best} in {order} order is still "
                     f"{err_rel:.0%} away, so the answer matches no known convention")
        return None, None, ev
    return best, order, ev


    # Reverse only bare pairs. Labelled x/y answers already name their axes;
    # applying a measured bare-pair order to them caused missed points.
_AXIS_LABELLED = re.compile(r'"(x|y|x_min|y_min|x_max|y_max)"\s*:')


def answer_is_labelled(text):
    """Whether the model named its axes in this answer."""
    return bool(_AXIS_LABELLED.search(text or ""))


def no_visible_answer_verdict(text, finish):
    """Classify a normal completion that produced no visible answer text."""
    if finish == "stop" and isinstance(text, str) and not text.strip():
        return {"kind": "no_visible_answer", "score": None,
                "detail": "the model stopped without a visible answer"}
    return None


def swap_pairs(values, order):
    """Reverse each coordinate pair when the model writes a position row first."""
    if order != "yx" or not values:
        return values
    return [[v[1], v[0]] for v in values]


def swap_box_pairs(boxes, order):
    """The same for a box: both corners are written row first."""
    if order != "yx" or not boxes:
        return boxes
    return [[b[1], b[0], b[3], b[2]] for b in boxes]


def _write_partial(out_path, records, total, reasoning) -> None:
    """Counts so far, for the progress feed. Never the run file itself."""
    got = [r for r in records if r]
    by = collections.Counter((r.get("verdict") or {}).get("kind") for r in got)
    # Readable means the answer reached a comparison at all, which is the same
    # test the page's out-of-the-box column uses.
    unreadable = {"truncated", "degenerate", "unparseable", "not_a_location", "no_visible_answer",
                  "engine_error", None, ""}
    readable = sum(n for k, n in by.items() if k not in unreadable)
    try:
        pathlib.Path(str(out_path) + ".partial.json").write_text(json.dumps({
            "generated_by": "ops/run_vllm_accuracy.py",
            "partial": True,
            "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "reasoning_arm": reasoning,
            "answers_back": len(got), "total": total,
            "readable": readable,
            "hits": by.get("hit", 0),
            "verdicts": {k: v for k, v in by.items() if k},
            "by_task": dict(collections.Counter(r["task"] for r in got)),
        }, indent=1))
    except Exception:
        pass                     # progress reporting must never break a run


# Use grey when withholding the image; black or white can be real content.
# Match the value used by the Moondream runner.
BLIND_GREY = (128, 128, 128)


def _encode(web_rel: str, root, send_px=None, blind: bool = False) -> str:
    """A native frame as base64 PNG. Runs in a thread, never on the loop.

    `send_px` is the size the admission check decided this frame may be. Left
    out, the frame goes at its published size, which is what a benchmark wants.
    Given, the frame is resampled with Lanczos, which is the highest quality
    filter PIL ships and therefore the one that blames the model least.

    `blind` replaces the content with uniform grey and keeps the shape. Every
    other part of the request stays identical, so the gap between a blind cell
    and a real one is the part of a score the photograph earned.
    """
    from PIL import Image as _Image
    from frames import accuracy_frame as _af
    frame = _af(web_rel, root)
    img = _Image.open(frame).convert("RGB")
    if send_px and list(send_px) != list(img.size):
        img = img.resize((int(send_px[0]), int(send_px[1])), _Image.LANCZOS)
    if blind:
        img = _Image.new("RGB", img.size, BLIND_GREY)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="an OpenAI-compatible /v1 base url")
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--model-key",
                    help="The id the site groups this model under. Without it a "
                         "run falls back to its display label, and a second run of "
                         "a model already on the board appears as a second model.")
    ap.add_argument("--model-label", default=None, help="how the page should name it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples",
                    default="data/cache/images/staged/method_examples.json")
    ap.add_argument("--tasks", default="point,detect,segment,query,ocr,caption")
    ap.add_argument("--datasets", default=None,
                    help=("Optional comma-separated dataset allowlist. With one task, "
                          "this keeps a contract cell on its exact frozen pairing."))
    ap.add_argument("--limit-per-task", type=int, default=200)
    ap.add_argument("--sample-manifest", default=None,
                    help="A JSON file naming the exact records to score, per task "
                         "and dataset pairing. See ops/samples/. With one, the "
                         "sample is stated and version controlled, and the run "
                         "writes the ids it scored into its own output. Without "
                         "one the run takes the head of the corpus in file order, "
                         "which is grouped by category and is not a random sample. "
                         "--limit-per-task is ignored when a manifest is given.")
    ap.add_argument("--queue-all", action="store_true",
                    help="Submit every request at once and let the engine schedule "
                         "them. This is the right setting when throughput is what "
                         "matters: the cold start ran at four in flight with nothing "
                         "queued and 3 percent of the KV cache in use, so the card "
                         "was idle waiting for work. It costs the latency column: "
                         "each record's time then includes how long it waited in "
                         "the queue, which is not a latency. The run records that it "
                         "did this so the number is not read as one.")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="Requests in flight. Left out, it is sized from the KV "
                         "cache the engine reports, which is the number that "
                         "decides how many sequences fit. Four was chosen by "
                         "hand for the cold start and was the bottleneck")
    ap.add_argument("--coordinate-space", default="probe",
                    help="probe (default) measures it from the model on a "
                         "calibration frame; infer guesses per answer, which "
                         "cannot separate pixels from 0-1000; or name it outright.")
    ap.add_argument("--reasoning", choices=("on", "off"), default="off",
                    help="Whether the model reasons before answering. Off is the "
                         "accuracy default, so a hybrid model is scored on an "
                         "answer it finished rather than on a truncated thought.")
    ap.add_argument("--oversize", choices=("refuse", "downscale"), default="refuse",
                    help="What to do with a photograph that does not fit the "
                         "window. refuse (default) declines the record and files "
                         "it as Input too large, which is the right behaviour for "
                         "a benchmark, because the frame a model is shown is part "
                         "of the measurement. downscale shrinks the frame to the "
                         "largest size that fits and records the scale on every "
                         "record. Downscaling answers more questions and measures "
                         "a different photograph, so it is off by default.")
    ap.add_argument("--warm-server", choices=("refuse", "record"), default="refuse",
                    help="What to do when this server has already served this "
                         "exact corpus. refuse (default) stops before the first "
                         "request, because the second pass reads the first pass's "
                         "caches and the times collapse for a reason that has "
                         "nothing to do with the model. record runs anyway and "
                         "stamps the run file as having an unpublishable latency, "
                         "which is the right setting when only the accuracy is "
                         "wanted. Restarting the server is the reset: vLLM's cache "
                         "reset endpoints are not registered unless the server was "
                         "started with VLLM_SERVER_DEV_MODE, and two of the three "
                         "do not report whether they worked.")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="One ceiling for every task in this run. Left out, each "
                         "task takes its own from ops/ceilings.py, which is the "
                         "right behaviour: a point and an outline do not need the "
                         "same budget. Given, it overrides the table for all of "
                         "them and is recorded as an override.")
    ap.add_argument("--structured", choices=("off", "json", "shape"), default="off",
                    help="Constrained decoding. json tells the engine to sample "
                         "only characters that can still form a document the "
                         "task's schema accepts, so an answer cannot come back "
                         "as prose or as a cut bracket. It applies to point, "
                         "detect and segment, and never to a prose task, where "
                         "a grammar would measure our schema and not the model. "
                         "shape keeps that shape and drops the bound on every "
                         "coordinate, so a model that writes on a 0 to 1000 grid "
                         "is able to say so. ops/shape_schemas.py holds the two "
                         "families and the measurement that separates them. "
                         "Off is the default because every published cell so far "
                         "ran without it.")
    ap.add_argument("--blind", action="store_true",
                    help="Withhold the photograph. Every frame becomes uniform "
                         "grey at its own size and the prompt, the ceiling and "
                         "the decode stay identical. What a blind cell scores is "
                         "the part of the answer the text alone earned, so it is "
                         "the floor under the matching real cell. A blind run is "
                         "a control and is never published as a model score.")
    ap.add_argument("--phase", default=None,
                    help="Which phase profile this run belongs to: cold, warm "
                         "or full. Given, ops/phase_profiles.yaml decides the "
                         "reader arm, the grammar, the fit rule, the thinking "
                         "bound and the answer ceiling, and the whole lever set "
                         "is stamped on the run header. Left out, the flags "
                         "above decide and the header records no phase, which "
                         "is right for a probe and wrong for a campaign.")
    a = ap.parse_args()

    # Give blind output an explicit suffix so it cannot overwrite a real run.
    if a.blind and not a.out.endswith(".blind.json"):
        a.out = a.out[:-5] + ".blind.json" if a.out.endswith(".json") else a.out + ".blind.json"
        print(f"blind run: writing {a.out} rather than the real results file",
              file=sys.stderr)

    import aiohttp
    from PIL import Image
    import frames as FR
    from frames import accuracy_frame
    import provenance as PROV
    import ceilings as CEIL
    import input_budget as IB
    import output_schemas as OS
    import shape_schemas as SHAPE
    import reader_rules as RR
    import phase_profile as PHASE

    # Apply the phase declaration to all controls and record the chosen values.
    # The flags alone previously left the reader arm at its import-time default.
    phase_stamp, levers = None, {}
    if a.phase:
        levers = PHASE.profile(a.phase)["levers"]
        phase_stamp = PHASE.stamp(a.phase)

        # THE READER ARM. This is the call that never existed.
        RR.set_arm(levers["reader_arm"])

        # `off` disables constrained decoding; `contract` lets the task choose.
        if levers["constrained_decoding"] == "off" and a.structured != "off":
            print(f"phase {a.phase}: --structured {a.structured} is overruled by "
                  f"the profile, which declares no constrained decoding",
                  file=sys.stderr)
            a.structured = "off"
        elif levers["constrained_decoding"] in ("json", "shape"):
            a.structured = levers["constrained_decoding"]

        # `none` sends the original image; `manage` checks its window cost.
        a.oversize = "downscale" if levers["fit_rule"] == "manage" else "refuse"

        # Require an answer ceiling only for phases declaring `per_task`.
        if levers["answer_ceiling"] == "per_task" and a.max_tokens is None:
            print(f"phase {a.phase}: the profile declares a per-task answer "
                  f"ceiling and this run was given no --max-tokens, so the "
                  f"ceiling falls back to ops/ceilings.py for the task.",
                  file=sys.stderr)
        if levers["answer_ceiling"] == "none" and a.max_tokens is not None:
            raise SystemExit(
                f"phase {a.phase} declares no answer ceiling and this run was "
                f"given --max-tokens {a.max_tokens}. One of the two is wrong. "
                f"Correct ops/phase_profiles.yaml or drop the flag.")

    # Use the declared fit rule for admission. Keying on the phase name
    # would give a new `fit_rule: none` phase the wrong check.
    fit_phase = ({"none": IB.COLD, "manage": IB.WARM}[levers["fit_rule"]]
                 if a.phase else None)

    # Record the schema family, since `structured: json` does not identify it.
    schema_family = (SHAPE.SHIPPED_FAMILY if a.structured == "json"
                     else SHAPE.FAMILY if a.structured == "shape"
                     else None)

    # Image token costs depend on the checkpoint. Without --model-key,
    # skip admission rather than guess whether a frame fits.
    model_key_for_budget = a.model_key if a.model_key in IB.MODEL_IDS else None
    if a.model_key and not model_key_for_budget:
        print(f"input budget: --model-key {a.model_key!r} is not in "
              f"ops/input_budget.py MODEL_IDS, so no admission check runs and "
              f"every frame goes at its published size.", file=sys.stderr)

    MD = load_graders()
    prompts = MD.load_prompts()

    # Check that the prompt contains the example promised by the phase.
    if a.phase:
        missing = PHASE_PROMPT.without_a_worked_example(prompts)
        if levers["worked_example_in_prompt"] and missing:
            raise SystemExit(
                f"phase {a.phase} declares a worked example in the prompt and "
                f"these prompts carry none: {', '.join(missing)}. The example "
                f"lives in site-src/benchmarks/src/lib/methodContent.yaml. Restore it, or correct "
                f"the declaration in ops/phase_profiles.yaml.")
        if not levers["worked_example_in_prompt"] and len(missing) < len(
                PHASE_PROMPT.EXAMPLE_BEARING):
            raise SystemExit(
                f"phase {a.phase} declares no worked example and the prompts "
                f"still carry one. Correct one of the two.")
    corpus = json.loads(pathlib.Path(a.examples).read_text())
    root = pathlib.Path(a.examples).parent
    wanted = [t.strip() for t in a.tasks.split(",") if t.strip()]
    wanted_datasets = {dataset.strip() for dataset in (a.datasets or "").split(",") if dataset.strip()}

    # Cap each task/dataset pair. A task-only cap took only the first
    # PointArena rows and omitted PixMo-Points. An explicit manifest wins.
    manifest = SAMPLE.load(a.sample_manifest) if a.sample_manifest else None
    if manifest:
        picked = SAMPLE.select(corpus["examples"], manifest,
                               wanted_tasks=set(wanted),
                               wanted_datasets=(wanted_datasets or None),
                               corpus_path=a.examples)
        print(f"sample: {manifest['name']} from {a.sample_manifest}, "
              f"{len(picked)} records. --limit-per-task is ignored.", file=sys.stderr)
    else:
        picked = []
        seen = collections.Counter()
        for e in corpus["examples"]:
            for t in (e.get("tasks") or [e.get("task")]):
                if t not in wanted:
                    continue
                if wanted_datasets and e.get("dataset") not in wanted_datasets:
                    continue
                k = (t, e.get("dataset") or "unknown")
                if seen[k] < a.limit_per_task:
                    seen[k] += 1
                    picked.append((t, e))
                break
    if not picked:
        print(json.dumps({"ok": False, "exit_code": 2, "error": "nothing selected"}))
        return 2

    # Which rows this run scored, written before the frames are rewritten below.
    # A run that cannot say which records it took is a number without a sample.
    selection = SAMPLE.selection_block(picked, corpus["examples"], manifest,
                                       a.limit_per_task)

    # The grader uses ex["served"] for pixel scaling. Set it to the
    # native image size sent here, not the repository's smaller web copy.
    for _, _e in picked:
        if _e.get("native"):
            _e["served"] = list(_e["native"])

    # A prior pass can leave images in vLLM's multimodal cache even if prefix
    # caching is off. Check freshness before timing; restart to clear it.
    frames = [(_e.get("frame") or "") for _, _e in picked]
    fingerprint = SF.corpus_fingerprint(a.served_name, a.examples,
                                        [_e.get("id") for _, _e in picked], frames)
    freshness = SF.admit(a.base, fingerprint, on_warm=a.warm_server,
                         out_path=str(a.out))
    if not freshness["admitted"]:
        print(json.dumps({"ok": False, "exit_code": 2,
                          "error": freshness["why"],
                          "server_freshness": freshness}, indent=1))
        print(f"\nREFUSED: {freshness['why']}\n"
              f"Restart the server, or pass --warm-server record to run it anyway "
              f"with the latency marked unpublishable.", file=sys.stderr)
        return 2
    if not freshness["latency_publishable"]:
        print(f"warm server: {freshness['why']}", file=sys.stderr)

    convention, axis_order = None, "xy"
    cal = {"ok": False, "why": "not run"}
    if a.coordinate_space == "probe":
        async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=300)) as s0:
            convention, measured_order, cal = await measure_convention(
                s0, a.base, a.served_name,
                a.max_tokens or CEIL.output_ceiling("point", a.reasoning == "on"),
                a.reasoning == "on", MD)
        axis_order = measured_order or "xy"
        print(f"coordinate space: {convention or 'not settled'} in {axis_order} order"
              f"  ({cal.get('why') or cal.get('answered')})", file=sys.stderr)
    elif a.coordinate_space != "infer":
        convention = a.coordinate_space
        cal = {"ok": True, "why": "given on the command line, not measured"}

    # --queue-all submits the full corpus to the engine scheduler.
    timers_before = PROV.engine_timers(a.base)
    # Read once here so the concurrency can be sized from what the engine got.
    prov_probe = PROV.capture(base=a.base, served_name=a.served_name)
    # Otherwise bound in-flight requests from reported KV-cache capacity.
    # Submitting the whole corpus makes queue wait dominate request time.
    if a.queue_all:
        in_flight = len(picked)
    elif a.concurrency:
        in_flight = a.concurrency
    else:
        obs = (prov_probe or {}).get("observed") or {}
        kv = obs.get("container") or {}
        # Size concurrency with this model's image token cost, not a
        # cross-model constant.
        try:
            import budget_chain as BC
            img, _ = BC.image_tokens(obs.get("model_id") or "", 1448, 1086)
        except Exception:
            img = None
        prompt_tokens = (img + 110) if img else CEIL.PROMPT_HEADROOM
        in_flight = CEIL.safe_concurrency(kv.get("kv_cache_tokens"),
                                          (a.tasks or "point").split(",")[0],
                                          a.reasoning == "on",
                                          prompt_tokens=prompt_tokens)
        print(f"in flight: {in_flight}, from {kv.get('kv_cache_tokens')} tokens of KV "
              f"and a {prompt_tokens} token prompt for this model", file=sys.stderr)
    sem = asyncio.Semaphore(in_flight)
    if a.queue_all:
        print(f"queue-all: handing all {len(picked)} requests to the engine at once. "
              f"Per record times will include queue wait.", file=sys.stderr)
    records: list = [None] * len(picked)
    t_start = time.perf_counter()

    async with aiohttp.ClientSession(
            # Limit silence between chunks, not total time: queue wait can
            # exceed a fixed request deadline when many records are in flight.
            timeout=aiohttp.ClientTimeout(total=None, sock_read=600,
                                          sock_connect=30)) as session:
        # prove the server answers before sending a corpus at it
        try:
            async with session.get(f"{a.base.rstrip('/')}/models") as r:
                await r.json()
        except Exception as exc:
            print(json.dumps({"ok": False, "exit_code": 2,
                              "error": f"{a.base} did not answer: {type(exc).__name__}"}))
            return 2

        # Whether the engine can bound the reasoning, asked once rather than
        # assumed from a version string. The fleet is not on one vLLM, and an
        # engine that does not know the field accepts it and ignores it.
        budget_field = {"supported": False, "why": None}
        if a.reasoning == "on":
            ok, why = await thinking_budget_supported(session, a.base, a.served_name)
            budget_field["supported"] = ok
            budget_field["why"] = (
                None if ok else
                (why or "this engine does not accept thinking_token_budget, so the "
                        "answer keeps its own ceiling but the reasoning is not bounded"))
            if not ok:
                print(f"thinking budget: {budget_field['why']}", file=sys.stderr)

        landed = {"n": 0}

        def _stub(i, task, e, why):
            """A record for an example that produced nothing usable."""
            return i, {
                "id": e.get("id"), "task": task, "dataset": e.get("dataset"),
                "call": "benchmark_prompt", "frame": e.get("frame"),
                "serving_path": "vllm", "notes": [], "parsed": {},
                "raw_text": None, "latency_ms": None,
                "verdict": {"kind": "engine_error", "score": None, "detail": why},
            }

        async def one_guarded(i, task, e):
            """Never raise, and never return None.

            This claimed to stop a run being lost to one example and did not.
            A path through one() returned nothing, gather collected a None, and
            the loop that unpacks each result died on it after all 1,200 answers
            were already in. Two thinking arms were lost that way, 15 minutes of
            work each, at the last step. So the guard now covers the empty return
            as well as the raised exception: whatever happens to one example, it
            becomes one record saying so.
            """
            try:
                out = await one(i, task, e)
                if out is None or len(out) != 2 or out[1] is None:
                    return _stub(i, task, e,
                                 "the runner produced no record for this example, "
                                 "which is a fault in the harness rather than a "
                                 "fact about the model")
                # Report as answers arrive. With the engine flooded, gather does
                # not return until every request is done, so a tally written
                # after it is a tally nobody can watch.
                if out and out[1] is not None:
                    records[out[0]] = out[1]
                    landed["n"] += 1
                    if landed["n"] % 25 == 0:
                        _write_partial(a.out, records, len(picked), a.reasoning)
                return out
            except Exception as exc:
                return i, {
                    "id": e.get("id"), "task": task, "dataset": e.get("dataset"),
                    "call": "benchmark_prompt", "frame": e.get("frame"),
                    "serving_path": "vllm", "notes": [], "parsed": {},
                    "raw_text": None, "latency_ms": None,
                    "verdict": {"kind": "unsupported", "score": None,
                                "detail": f"this example raised before it could be "
                                          f"scored: {type(exc).__name__}: {exc}"}}

        def _admission(task, e):
            """Whether this photograph fits, before anything is sent.

            The check is ours and it is stricter than the engine's. vLLM 0.27.1
            refuses only when the prompt alone exceeds the window; a prompt that
            leaves no room for the output budget is admitted and the budget is
            silently cut to what is left. So a cell can run to completion under a
            budget nobody declared, and the run file still records the budget we
            asked for. Deciding here makes the outcome honest and makes it the
            same on both serving paths.
            """
            px = e.get("native") or e.get("served")
            if not px or len(px) != 2 or not model_key_for_budget:
                return None
            try:
                if fit_phase is None:
                    return IB.fit_frame(model_key_for_budget, task,
                                        a.reasoning, int(px[0]), int(px[1]))
                # The phase chooses whether to send the image whole or shrink it to fit.
                return IB.fit_request(model_key_for_budget, task, a.reasoning,
                                      int(px[0]), int(px[1]), phase=fit_phase)
            except Exception:
                return None

        async def one(i, task, e):
            async with sem:
                # Encode PNG off the event loop so requests can keep streaming.
                fit = _admission(task, e)
                send_px = None
                if fit and fit["outcome"] == "refuse":
                    # A local admission refusal is not a model answer; count it as
                    # Input too large.
                    return i, {
                        "id": e.get("id"), "task": task, "dataset": e.get("dataset"),
                        "call": "benchmark_prompt", "frame": e.get("frame"),
                        "frame_source": "native", "serving_path": "vllm",
                        "frame_px": list(e.get("native") or []),
                        "reasoning_arm": a.reasoning, "notes": [], "parsed": {},
                        "raw_text": None, "latency_ms": None, "stop_reason": None,
                        "admission": fit,
                        "verdict": {"kind": "input_too_large", "score": None,
                                    "detail": fit["why"]},
                    }
                if fit and fit["outcome"] in ("downscale", "shrink"):
                    if a.oversize == "refuse":
                        return i, {
                            "id": e.get("id"), "task": task, "dataset": e.get("dataset"),
                            "call": "benchmark_prompt", "frame": e.get("frame"),
                            "frame_source": "native", "serving_path": "vllm",
                            "frame_px": list(e.get("native") or []),
                            "reasoning_arm": a.reasoning, "notes": [], "parsed": {},
                            "raw_text": None, "latency_ms": None, "stop_reason": None,
                            "admission": dict(fit, outcome="refuse",
                                              why=fit["why"] + ". This run was "
                                                  "started with --oversize refuse, "
                                                  "so the frame was not shrunk."),
                            "verdict": {"kind": "input_too_large", "score": None,
                                        "detail": fit["why"]},
                        }
                    send_px = fit["sent_px"]
                b64 = await asyncio.to_thread(_encode, e["frame"], root, send_px,
                                              a.blind)
                sent, target, _ = MD.build_sent_prompt(task, prompts.get(task, ""), e)
                # Point and outline answers need different token limits.
                declared = (a.max_tokens if a.max_tokens is not None
                            else CEIL.output_ceiling(task, a.reasoning == "on"))
                # The split, on the reasoning arm only. The prompt is counted
                # through the engine's own /tokenize with the photograph in it,
                # because a count from another model is a different number.
                prompt_tokens, window, probe_error = None, None, None
                if a.reasoning == "on":
                    prompt_tokens, window, probe_error = await prompt_token_count(
                        session, a.base, a.served_name, sent, b64)
                ceiling, budget, allowance = split_ceiling(
                    CEIL.BASE.get(task, CEIL.MIN_CEILING), declared,
                    a.reasoning == "on", window, prompt_tokens, probe_error)
                if a.phase and levers["thinking_bound"] == "none":
                    # Cold phases leave reasoning unbounded and record that choice.
                    ceiling, budget = declared, None
                    allowance = dict(allowance or {},
                                     thinking_token_budget_sent=None,
                                     bounded_by_phase=False,
                                     why=(f"phase {a.phase} declares no thinking "
                                          f"bound, so the whole {declared:,} "
                                          f"token ceiling is the answer's"))
                elif a.phase:
                    allowance = dict(allowance or {}, bounded_by_phase=True)
                if budget is not None and not budget_field["supported"]:
                    # The ceiling half still applies. The engine cannot bound
                    # the reasoning, so nothing pretends that it did.
                    allowance["thinking_token_budget_sent"] = None
                    allowance["why"] = budget_field["why"]
                    budget = None
                elif budget is not None:
                    allowance["thinking_token_budget_sent"] = budget
                if ceiling is None:
                    # Keep refusals in the denominator when the window cannot
                    # hold the prompt and the reserved answer tokens.
                    return i, {
                        "id": e["id"], "task": task, "dataset": e.get("dataset"),
                        "call": "benchmark_prompt", "frame": e["frame"],
                        "frame_source": "native", "serving_path": "vllm",
                        "frame_px": list(e.get("native") or []),
                        "reasoning_arm": a.reasoning, "notes": [], "parsed": {},
                        "raw_text": None, "latency_ms": None, "stop_reason": None,
                        "admission": fit, "output_allowance": allowance,
                        "verdict": {"kind": "input_too_large", "score": None,
                                    "detail": allowance["why"]},
                    }
                rec = {"id": e["id"], "task": task, "dataset": e.get("dataset"),
                       "call": "benchmark_prompt", "frame": e["frame"],
                       "frame_source": "native", "serving_path": "vllm",
                       "frame_px": list(e.get("native") or []),
                       "reasoning_arm": a.reasoning, "axis_order": axis_order,
                       # Record sent image dimensions, including when no resize occurred.
                       "admission": fit,
                       "frame_sent_px": list(send_px) if send_px else list(e.get("native") or []),
                       "frame_scale": (fit or {}).get("scale", 1.0),
                       "sent_prompt": sent, "notes": [], "parsed": {},
                       # Keep request controls for diagnosing failed responses, not
                       # the image payload.
                       "request_controls": {
                           "max_tokens": ceiling, "stream": True,
                           "enable_thinking": a.reasoning == "on",
                           # The reasoning bound as it was sent, so a reader can
                           # tell a request that was bounded from one that was
                           # not without inferring it from the answer.
                           "thinking_token_budget": budget,
                           "ignore_eos": "not_sent", "min_tokens": "not_sent",
                           # Named on every record rather than only in the run
                           # header, because a reader compares two records and
                           # must see that one was constrained and one was not.
                           "structured": a.structured,
                           # Record the schema family; its valid coordinate range varies.
                           "schema_family": schema_family,
                           "blind": bool(a.blind),
                       },
                       "verdict": None, "raw_text": None, "latency_ms": None}
                # Save window, prompt count, answer limit and reasoning allowance
                # so this request's ceiling can be checked.
                if allowance is not None:
                    rec["output_allowance"] = allowance
                t0 = time.perf_counter()
                rfmt = (OS.response_format(task) if a.structured == "json"
                        else SHAPE.response_format(task) if a.structured == "shape"
                        else None)
                text, err, finish, timing, trace = await ask(
                                              session, a.base, a.served_name,
                                              sent, b64, ceiling,
                                              a.reasoning == "on", rfmt, budget)
                rec["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            # Save queue-plus-prefill and generation time separately. Timing
            # failures must not prevent an answer record from being written.
            if timing:
                rec["timing"] = timing
            rec["stop_reason"] = finish
            rec["raw_text"] = text
            # Recorded, never graded. Empty on a run served without a reasoning parser,
            # which is itself the signal that the trace was concatenated into raw_text.
            rec["reasoning_text"] = trace
            rec["reasoning_chars"] = len(trace or "")
            if err:
                rec["verdict"] = {"kind": "unsupported", "detail": err, "score": None}
                return i, rec
            # a cut answer is unreadable, not wrong
            if finish == "length":
                rec["verdict"] = {"kind": "truncated", "score": None,
                                  "detail": f"the answer hit the {ceiling} token "
                                            "ceiling and was never finished"}
                return i, rec
            if (no_visible_answer := no_visible_answer_verdict(text, finish)) is not None:
                rec["verdict"] = no_visible_answer
                return i, rec
            # Record the reader rules used on this answer, including any
            # fallback, so scores can be traced to their interpretation.
            RR.reset()
            MD.MD.clear_decision()
            # Use the prompt's declared coordinate space for grading; wrappers
            # that convert coordinates must update declared_space.
            prompt_space = declared_space(rec.get("sent_prompt"))
            try:
                if task == "point":
                    structured, pts, note = MD.MD.extract_json_points(text)
                    if axis_order == "yx" and pts and not answer_is_labelled(text):
                        pts = swap_pairs(pts, axis_order)
                        rec["notes"].append(
                            "this model was measured to write a position row "
                            "first, so each pair was read as y then x")
                    parsed, _, _, v, notes = MD.grade_point(
                        e, pts, note, structured, known_convention=convention,
                        declared_convention=prompt_space)
                elif task == "detect":
                    boxes, key_note, note = MD.extract_boxes(text)
                    if axis_order == "yx" and boxes and not answer_is_labelled(text):
                        boxes = swap_box_pairs(boxes, axis_order)
                        rec["notes"].append(
                            "this model was measured to write a position row "
                            "first, so each corner was read as y then x")
                    parsed, _, _, v, notes = MD.grade_detect(
                        e, text, boxes, key_note, note, "benchmark_prompt",
                        known_convention=convention, declared_convention=prompt_space)
                elif task == "segment":
                    parsed, _, _, v, notes = MD.grade_segment(
                        e, text, known_convention=convention, declared_convention=prompt_space)
                elif task in ("caption", "summarize"):
                    g = MD.grade_caption if task == "caption" else MD.grade_summarize
                    parsed, _, v, notes = g(e, text, "benchmark_prompt")
                else:
                    g = MD.grade_query if task == "query" else MD.grade_ocr
                    parsed, _, v, notes = g(e, text)
                rec["parsed"].update(parsed or {})
                rec["verdict"] = v
                rec["notes"].extend(notes or [])
            except Exception as gx:
                rec["verdict"] = {"kind": "unscorable", "score": None,
                                  "detail": f"grader raised: {type(gx).__name__}: {gx}"[:200]}
            rec["rules_fired"] = RR.fired()
            # Store the coordinate convention used to read this answer.
            decision = MD.MD.last_decision()
            if decision:
                rec["coordinate_reading"] = decision
            return i, rec

        done = await asyncio.gather(
            *[one_guarded(i, t, e) for i, (t, e) in enumerate(picked)])

    # Belt as well as braces. A single malformed element must not discard every
    # answer that came back with it, which is exactly what happened twice.
    bad = [x for x in done if not (isinstance(x, tuple) and len(x) == 2)]
    if bad:
        print(f"{len(bad)} result(s) came back in a shape this loop cannot read and "
              f"were dropped; the rest are kept.", file=sys.stderr)
    for i, rec in [x for x in done if isinstance(x, tuple) and len(x) == 2]:
        records[i] = rec
        v = (rec.get("verdict") or {}).get("kind", "ok")
        print(f"  {rec['id']}  {rec['task']:<10} {v}@{rec['latency_ms']}ms", flush=True)
        # Write partial counts to a sidecar; an incomplete run file must
        # not be read as a finished measurement.
        if (i + 1) % 25 == 0 or (i + 1) == len(picked):
            _write_partial(a.out, records, len(picked), a.reasoning)

    # Read server counters after the run to check cache freshness.
    freshness = SF.close(freshness, a.base, records=len(picked),
                         distinct_frames=len(set(frames)))
    if not freshness["latency_publishable"]:
        print(f"latency not publishable: {freshness['why']}", file=sys.stderr)

    # Record engine version, argv, image digest, card and weights commit
    # from the machine that ran this cell.
    prov = PROV.close(
        PROV.capture(base=a.base, served_name=a.served_name,
                     asked_for={"max_tokens": a.max_tokens,
                                "max_tokens_source": ("override on the command line"
                                                      if a.max_tokens is not None
                                                      else "ops/ceilings.py, per task"),
                                "ceilings_used": {
                                    t: CEIL.output_ceiling(t, a.reasoning == "on")
                                    for t in (a.tasks or "").split(",") if t},
                                # Store the effective bound from this request;
                                # the default ceiling alone does not show what ran.
                                "split_ceiling": {
                                    "applies": a.reasoning == "on",
                                    "rule": ("answer_ceiling = ops/ceilings.py BASE[task]; "
                                             f"thinking_allowance = min({THINKING_ALLOWANCE_CAP}, "
                                             "max_model_len - prompt_tokens - answer_ceiling); "
                                             "max_tokens = answer_ceiling + thinking_allowance"),
                                    "thinking_allowance_cap": THINKING_ALLOWANCE_CAP,
                                    "minimum_thinking_allowance": MIN_THINKING_ALLOWANCE,
                                    "prompt_tokens_source": "POST /tokenize, per record",
                                    "thinking_token_budget_supported":
                                        budget_field["supported"],
                                    "thinking_token_budget_note": budget_field["why"]},
                                "concurrency": a.concurrency,
                                "reasoning_arm": a.reasoning,
                                "tasks": a.tasks,
                                "limit_per_task": a.limit_per_task,
                                "sample_manifest": a.sample_manifest,
                                "sample_name": (manifest or {}).get("name"),
                                "coordinate_space_arg": a.coordinate_space,
                                "structured": a.structured,
                                "schema_family": schema_family,
                                "model_key": a.model_key,
                                "model_label": a.model_label},
                     corpus_path=a.examples),
        {"engine_timing": PROV.engine_timing_delta(timers_before,
                                                   PROV.engine_timers(a.base)),
         "thinking_evidence": PROV.thinking_evidence(records, a.reasoning == "on"),
         "native_frames_root": str(FR.NATIVE_ROOT),
         "message_order": MSG.provenance_block(),
         "server_freshness": freshness,
         # Read the active rule from the module so the header matches grading.
         "reader_rules_arm": RR.arm_in_force(),
         "reader_rules_active": RR.active(),
         # The whole lever set, not the phase's name. A profile can change
         # between two runs that both call themselves cold, and then two
         # incomparable runs carry the same word.
         "phase_profile": phase_stamp})

    out = {"generated_by": "ops/run_vllm_accuracy.py",
           "model": a.model_label or a.served_name,
           "provenance": prov,
           # Written even when it is None, so a run that omits it is visibly
           # missing an id rather than silently inheriting its own label as one.
           "model_key": a.model_key,
           # The rows this run scored, named. Every earlier run recorded only a
           # count, so the sample had to be recovered by reading the answers back.
           "selection": selection,
           "run": {"loader": "vLLM over HTTP", "base": a.base,
                   "served_name": a.served_name, "concurrency": a.concurrency,
                   "max_tokens": a.max_tokens, "reasoning_arm": a.reasoning,
                   # Mark whether recorded wall times include queue wait.
                   "queue_all": bool(a.queue_all),
                   # Record constraints and blind mode in the header for
                   # cross-run comparisons.
                   "structured": a.structured,
                   "schema_family": schema_family,
                   "blind": bool(a.blind),
                   "blind_note": ("Every frame was replaced with uniform grey at "
                                  "its own size. These scores are a floor on what "
                                  "the text alone earns and are never a model "
                                  "score." if a.blind else
                                  "The photograph was sent."),
                   # What was actually in flight, not what was asked for. Left
                   # unset on the command line this is measured, so the run has
                   # to say what it settled on.
                   "in_flight": in_flight,
                   "in_flight_source": ("--queue-all, the whole corpus at once"
                                        if a.queue_all else
                                        "named on the command line"
                                        if a.concurrency else
                                        "sized from the engine's KV cache"),
                   # Multiple in-flight requests include queue wait in wall time.
                   # Use each record's first-token split for generation latency.
                   "latency_includes_queue_wait": bool(a.queue_all) or in_flight > 1,
                   # Which copy of every frame this run read. The default root
                   # is a stale 45 frame cache, so a run that does not record
                   # this cannot say afterwards what the model was shown.
                   "native_frames_root": str(FR.NATIVE_ROOT),
                   "coordinate_space": convention, "axis_order": axis_order,
                   "coordinate_space_evidence": cal,
                   # Whether a time from this run may be quoted. False means the
                   # server had already been shown these frames, so the numbers
                   # describe a cache. The accuracy is unaffected either way.
                   "latency_publishable": freshness["latency_publishable"],
                   "server_freshness": freshness,
                   "message_order": MSG.provenance_block(),
                   "wall_s": round(time.perf_counter() - t_start, 1)},
           "answers": records}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"ok": True, "records": len(records), "out": a.out}))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
