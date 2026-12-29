#!/usr/bin/env python3
"""Small web server around main.py: takes a song, measures it, asks a language model for the story, saves ratings.

    python server.py                     then open http://localhost:8000
Settings (environment): PORT, DEEPSEEK_API_KEY, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, ACCESS_CODE, ADMIN_CODE, DATA_DIR. See README.md.
"""
import csv, hmac, io, json, os, queue, re, secrets, sqlite3, tempfile, threading, time, traceback
import urllib.error, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import main as pipe

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DATA_DIR", HERE / "data"))
ACCESS, ADMIN = os.environ.get("ACCESS_CODE", ""), os.environ.get("ADMIN_CODE", "")
MAX_FILE = 60 * 1024 * 1024
MAX_WAITING = 12
PER_HOUR = int(os.environ.get("SONGS_PER_HOUR", 10))      # per visitor
LANGS = {"en": "English", "zh": "Simplified Chinese", "ja": "Japanese"}
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".json": "application/json",
         ".woff2": "font/woff2", ".png": "image/png", ".svg": "image/svg+xml"}

jobs, todo, lock, recent = {}, queue.Queue(), threading.Lock(), {}

# The button "Write it with DeepSeek". The key stays in this process: the page only learns whether the button may be shown.
DS_KEY = os.environ.get("DEEPSEEK_API_KEY", "").strip()
DS_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
DS_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
DS_ON = bool(DS_KEY and ACCESS)                           # never without an access code, because every story costs money
DS_HOUR = int(os.environ.get("STORIES_PER_HOUR", 10))     # per visitor
DS_DAY = int(os.environ.get("STORIES_PER_DAY", 100))      # requests to DeepSeek from all visitors together
WRONG_CODES = 10                                          # per visitor and hour
stories, asked, clicks, wrong = {}, [], {}, {}


def db():
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / "results.db", timeout=20)
    c.execute("CREATE TABLE IF NOT EXISTS songs(id TEXT PRIMARY KEY, time TEXT, language TEXT, model TEXT, result TEXT)")
    c.execute("CREATE TABLE IF NOT EXISTS answers(song TEXT, model TEXT, story TEXT, time TEXT, name TEXT, title TEXT, known TEXT, own_image TEXT, "
              "fit TEXT, parts TEXT, comment TEXT, PRIMARY KEY(song, model))")
    return c


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def work():
    """One song at a time, so several visitors do not slow each other down."""
    while True:
        i = todo.get()
        job = jobs[i]
        try:
            def tell(step, share):
                job.update(step=step, share=round(share, 3))
            res = pipe.analyse(job["file"], tell)
        except ValueError as e:
            job.update(step="failed", error=str(e))
            continue
        except Exception:
            traceback.print_exc()
            job.update(step="failed", error="The song could not be measured.")
            continue
        finally:
            Path(job["file"]).unlink(missing_ok=True)      # the audio is never kept
        res["prompt"] = pipe.build_prompt(res["text"], LANGS[job["lang"]])
        if os.environ.get("LLM_API_KEY"):
            job.update(step="story", share=0)
            for _ in range(2):
                try:
                    res["story"] = pipe.parse_story(pipe.ask_model(res["prompt"]), len(res["parts"]))
                    res["story_model"] = os.environ.get("LLM_MODEL", "claude-opus-5-6")
                    break
                except Exception as e:
                    print("language model:", type(e).__name__, str(e)[:200], flush=True)
        with db() as c:
            c.execute("INSERT OR REPLACE INTO songs VALUES(?,?,?,?,?)",
                      (i, now(), job["lang"], os.environ.get("LLM_MODEL", "claude-opus-5-6") if res.get("story") else "", json.dumps(res, ensure_ascii=False)))
        job.update(step="done", share=1, result=res)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None                                       # the key must not travel to another address


def ask_deepseek(prompt):
    body = dict(model=DS_MODEL, messages=[dict(role="user", content=prompt)], response_format=dict(type="json_object"), stream=False)
    rq = urllib.request.Request(DS_URL + "/chat/completions", json.dumps(body).encode(),
                                {"Content-Type": "application/json", "Authorization": "Bearer " + DS_KEY})
    with urllib.request.build_opener(NoRedirect).open(rq, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


def write_story(job, prompt, parts):
    """Runs beside the measuring. A second try only if the answer had the wrong form."""
    for _ in range(2):
        with lock:
            t = time.time()
            asked[:] = [x for x in asked if t - x < 86400]
            if len(asked) >= DS_DAY:
                break
            asked.append(t)
        try:
            job.update(story=pipe.parse_story(ask_deepseek(prompt), parts), state="done")
            return
        except urllib.error.HTTPError as e:
            why = {401: "the key is wrong", 402: "the account has no credit left", 429: "too many requests", 503: "DeepSeek is overloaded"}
            print("DeepSeek:", e.code, why.get(e.code, ""), flush=True)
            break
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            print("DeepSeek: the answer had the wrong form", flush=True)
        except Exception as e:
            print("DeepSeek:", type(e).__name__, flush=True)
            break
    job["state"] = "failed"


class Handler(BaseHTTPRequestHandler):
    server_version = "pipe"
    timeout = 120

    def log_message(self, *a):
        pass

    def send(self, code, body, kind="application/json", extra=()):
        b = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)).encode()
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(b))), ("X-Content-Type-Options", "nosniff"), *extra):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def body(self, limit):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= limit:
            self.close_connection = True
            return None
        return self.rfile.read(n)

    def visitor(self):
        # the last entry is the one that the web server in front (nginx) added; earlier ones can be made up by the visitor
        return (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[-1].strip()

    def refused(self):
        """Checks the access code. Answers and returns True if the visitor may not go on."""
        if not ACCESS:
            return False
        who, t = self.visitor(), time.time()
        with lock:
            tries = wrong[who] = [x for x in wrong.get(who, []) if t - x < 3600]
            if len(tries) < WRONG_CODES:
                if hmac.compare_digest(unquote(self.headers.get("X-Code") or "").encode(), ACCESS.encode()):
                    wrong.pop(who)
                    return False
                tries.append(t)
        self.close_connection = True
        self.send(403, dict(error="code"))
        return True

    def start_story(self, i):
        if not DS_ON:
            self.close_connection = True
            return self.send(404, dict(error="off"))
        if self.refused():
            return
        try:
            lang = json.loads(self.body(1000) or b"").get("language")
        except (ValueError, AttributeError):
            lang = None
        with db() as c:
            row = c.execute("SELECT result FROM songs WHERE id=?", (i,)).fetchone()
        if lang not in LANGS or not row:
            return self.send(400, dict(error="not ready"))
        res = json.loads(row[0])                          # the question comes from here, never from the visitor
        who, t = self.visitor(), time.time()
        with lock:
            if stories.get(i, {}).get("state") == "writing":
                return self.send(202, dict(state="writing"))
            mine = clicks[who] = [x for x in clicks.get(who, []) if t - x < 3600]
            busy = len(mine) >= DS_HOUR or sum(t - x < 86400 for x in asked) >= DS_DAY
            if not busy:
                mine.append(t)
                job = stories[i] = dict(state="writing", model=f"DeepSeek ({DS_MODEL})")
                for old in list(stories)[:-200]:
                    if stories[old]["state"] != "writing":
                        del stories[old]
        if busy:
            return self.send(429, dict(error="limit"))
        threading.Thread(target=write_story, args=(job, res["prompts"][lang], len(res["parts"])), daemon=True).start()
        self.send(202, dict(state="writing"))

    def do_GET(self):
        path, _, query = self.path.partition("?")
        if path == "/api/info":
            return self.send(200, dict(code=bool(ACCESS), story=bool(os.environ.get("LLM_API_KEY")), deepseek=DS_ON))
        m = re.fullmatch(r"/api/songs/([a-f0-9]{16})/story", path)
        if m:
            j = stories.get(m[1])
            return self.send(200, {k: j[k] for k in ("state", "story", "model") if k in j}) if j else self.send(404, dict(error="not found"))
        m = re.fullmatch(r"/api/songs/([a-f0-9]{16})", path)
        if m:
            j = jobs.get(m[1])
            if not j:
                return self.send(404, dict(error="not found"))
            ahead = sum(1 for q in list(todo.queue) if jobs[q]["n"] < j["n"]) if j["step"] == "waiting" else 0
            return self.send(200, dict(step=j["step"], share=j["share"], ahead=ahead, error=j.get("error"), result=j.get("result")))
        if path == "/api/results.csv":
            code = re.search(r"(?:^|&)code=([^&]*)", query)
            if not ADMIN or not code or not hmac.compare_digest(unquote(code[1]).encode(), ADMIN.encode()):
                return self.send(403, dict(error="wrong code"))
            return self.results()
        name = "index.html" if path == "/" else path[1:]
        f = HERE / "web" / name
        if re.fullmatch(r"[\w-]+\.\w+", name) and f.suffix in TYPES and f.is_file():
            return self.send(200, f.read_bytes(), TYPES[f.suffix], [("Cache-Control", "no-cache")])
        self.send(404, dict(error="not found"))

    def results(self):
        s = io.StringIO()
        w = csv.writer(s)
        w.writerow(["time", "name", "title", "knew the song", "own image", "story fits", "parts that fit", "parts marked", "comment",
                    "language model", "story", "type", "singer", "song id"])
        safe = lambda v: "'" + v if v and v[0] in "=+-@\t\r" else v      # a spreadsheet must not run it as a formula
        with db() as c:
            for r in c.execute("SELECT a.time, name, title, known, own_image, fit, parts, comment, result, song, a.model, story FROM answers a "
                               "JOIN songs s ON s.id = a.song ORDER BY a.time"):
                res, marks = json.loads(r[8]), [x for x in json.loads(r[6]) if x]
                w.writerow([safe(str(x)) for x in (r[0], r[1], r[2], r[3], r[4], r[5], marks.count("yes"), len(marks), r[7],
                           r[10], (json.loads(r[11]) or res.get("story") or {}).get("image", ""), (res["whole"].get("style") or res["whole"]["type"])[0][0], res["whole"]["singer"]["label"], r[9])])
        self.send(200, "\ufeff" + s.getvalue(), "text/csv; charset=utf-8", [("Content-Disposition", 'attachment; filename="results.csv"')])

    def do_POST(self):
        path, _, query = self.path.partition("?")
        if path == "/api/songs":
            if self.refused():
                return
            who, t = self.visitor(), time.time()
            with lock:
                recent[who] = [x for x in recent.get(who, []) if t - x < 3600]
                busy = todo.qsize() >= MAX_WAITING or len(recent[who]) >= PER_HOUR
                if not busy:
                    recent[who].append(t)
            if busy:
                self.close_connection = True
                return self.send(429, dict(error="busy"))
            b = self.body(MAX_FILE)
            if b is None:
                return self.send(413, dict(error="size"))
            lang = re.search(r"(?:^|&)lang=(en|zh|ja)(?:&|$)", query)
            f = tempfile.NamedTemporaryFile(prefix="song_", delete=False)
            f.write(b)
            f.close()
            i = secrets.token_hex(8)
            with lock:
                jobs[i] = dict(step="waiting", share=0, file=f.name, lang=lang[1] if lang else "en", n=len(jobs))
                for old in list(jobs)[:-200]:
                    if jobs[old]["step"] in ("done", "failed"):
                        jobs[old].pop("result", None)
            todo.put(i)
            return self.send(200, dict(id=i))
        m = re.fullmatch(r"/api/songs/([a-f0-9]{16})/story", path)
        if m:
            return self.start_story(m[1])
        m = re.fullmatch(r"/api/songs/([a-f0-9]{16})/answer", path)
        if m:
            b = self.body(40000)
            with db() as c:
                known = c.execute("SELECT model, result FROM songs WHERE id=?", (m[1],)).fetchone()
            if b is None or not known:
                return self.send(400, dict(error="not ready"))
            try:
                a = json.loads(b)
                text = lambda k, n: str(a.get(k) or "")[:n]
                parts = [x if x in ("yes", "no") else "" for x in list(a.get("parts") or [])[:60]]
                pasted = a.get("story") or None        # a story from another language model, pasted in by the visitor
                own = stories.get(m[1], {}) if a.get("written") else {}
                if own.get("story"):                   # written with the button: keep what DeepSeek really sent
                    pasted = own["story"]
                elif pasted:
                    pasted = pipe.parse_story(json.dumps(pasted), len(json.loads(known[1])["parts"]))
                    pasted = {k: v[:3000] if isinstance(v, str) else [x[:1000] for x in v] for k, v in pasted.items()}
                fit = a.get("fit") if a.get("fit") in ("yes", "partly", "no") else ""
            except (ValueError, AttributeError, TypeError, KeyError):
                return self.send(400, dict(error="bad answer"))
            with db() as c:
                c.execute("INSERT OR REPLACE INTO answers VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                          (m[1], own["model"] if own.get("story") else "pasted: " + text("model", 60) if pasted else known[0], json.dumps(pasted, ensure_ascii=False), now(), text("name", 60), text("title", 200), text("known", 5), text("own", 3000), fit, json.dumps(parts), text("comment", 3000)))
            return self.send(200, dict(ok=True))
        self.close_connection = True
        self.send(404, dict(error="not found"))


if __name__ == "__main__":
    db().close()
    threading.Thread(target=work, daemon=True).start()
    port = int(os.environ.get("PORT", 8000))
    print(f"Open http://localhost:{port}", "| story:", "on" if os.environ.get("LLM_API_KEY") else "off, set LLM_API_KEY", flush=True)
    print("DeepSeek button:", f"on, {DS_MODEL}" if DS_ON else "off, set " + ("ACCESS_CODE too" if DS_KEY else "DEEPSEEK_API_KEY and ACCESS_CODE"), flush=True)
    ThreadingHTTPServer((os.environ.get("HOST", "127.0.0.1"), port), Handler).serve_forever()
