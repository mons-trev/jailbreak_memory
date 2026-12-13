"""Parallel local requests with a content-addressed cache."""

import json, os, time, threading, itertools
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
from data import RUN
from agents import READ, reader_prompt
from planner import digest

PORTS = os.environ.get("PORTS", "8077").split(",")
ports = itertools.cycle(PORTS)
cache = RUN / "cache"
cache.mkdir(exist_ok=True, parents=True)


usage = []


def call(body):
    answer, tokens = request_cached(body)
    usage.append(tokens)
    return answer, tokens


def request_cached(body):
    path = cache / (digest(body) + ".json")
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(4):
        port = next(ports)
        req = Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(req, timeout=300) as response:
                payload = json.load(response)
            text = payload["choices"][0]["message"]["content"].strip()
            if "response_format" in body:
                json.loads(text)
            if body["max_tokens"] == 1 and text not in ("A", "B"):
                raise ValueError("Invalid verdict")
            result = [text, payload["usage"]["prompt_tokens"]]
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(result))
            # Concurrent seeds can issue the same Reader prompt. First valid response wins.
            try:
                os.link(tmp, path)
            except FileExistsError:
                return json.loads(path.read_text())
            finally:
                tmp.unlink()
            return result
        except (OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def parallel(fn, items):
    with ThreadPoolExecutor(min(128, 32 * len(PORTS))) as pool:
        return list(pool.map(fn, items))


def reader(text):
    response, n = call(reader_prompt(["deliverable", "qualifier"], READ, text))
    return json.loads(response), n
