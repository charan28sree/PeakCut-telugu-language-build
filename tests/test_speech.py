"""Speech models for other spoken languages (Arabic, then Telugu): downloading one only when asked, removing it,
choosing the language for a video or a creator, Arabic and Telugu words, Telugu sideloaded from a file, and the second
machine never using the wrong language's model.
Runs against the code directly, with its own empty data folder; nothing is downloaded."""
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-speech-")
os.environ.pop("PEAKCUT_MODELS", None)          # models are made and removed: only ever inside this test's folder
os.environ.update(DATABASE_URL="", PEAKCUT_ACCOUNTS="0", PEAKCUT_FETCH_MODEL="0", PEAKCUT_AI_KEY="", PEAKCUT_AI_KEY_FILE="",
                  PEAKCUT_PUBLIC_URL="http://127.0.0.1:8765")
sys.path.insert(0, ".")
from fastapi.testclient import TestClient  # noqa: E402

from studio import brain, config, creators, db, fetch_model, jobs, live, server, transcribe  # noqa: E402

db.init()
fails = []
BASE = "http://127.0.0.1:8765"
ORIGIN = {"Origin": BASE}
c = TestClient(server.app, base_url=BASE, follow_redirects=False)


def check(name, got, want=True):
    ok = want(got) if callable(want) else got == want
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"   got {ascii(got)}"))
    ok or fails.append(name)


assert str(config.MODELS_DIR).startswith(os.environ["PEAKCUT_DATA"]), "the test must only touch its own folder"
downloads = []


def archive(name):
    """A tiny stand-in for the real archive: the right folder name, the four files."""
    src = Path(tempfile.mkdtemp(prefix="pc-tar-")) / name
    src.mkdir()
    for n in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
        (src / n).write_bytes(b"model")
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:bz2") as t:
        t.add(src, arcname=name)
    return out.getvalue()


ARCHIVES = {k: archive(m[1]) for k, m in fetch_model.MODELS.items()}
tampered = set()      # languages whose download is swapped for a different file


class Answer(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}


def fake_open(url, timeout=None):
    downloads.append(url)
    lang = next(k for k, m in fetch_model.MODELS.items() if m[2] == url)
    return Answer(ARCHIVES[lang] + (b"changed" if lang in tampered else b""))


# ---- the list of models, and where Arabic comes from
check("English, Arabic and Telugu are known", sorted(fetch_model.MODELS), ["ar", "en", "te"])
check("Arabic is downloaded from its own address, not English's", fetch_model.MODELS["ar"][2] != fetch_model.MODELS["en"][2], True)
check("Arabic's address names one fixed version of the file, not the latest",
      fetch_model.MODELS["ar"][2], lambda u: "/resolve/main/" not in u and re.search(r"/resolve/[0-9a-f]{40}/", u))
check("Arabic's fingerprint is known, so the download is checked", fetch_model.MODELS["ar"][5], lambda h: re.fullmatch(r"[0-9a-f]{64}", h))
mirror = subprocess.run([sys.executable, "-c", "from studio import fetch_model as f; print(f.MODELS['ar'][2]); print(f.MODELS['ar'][5])"],
                        env={**os.environ, "PEAKCUT_ASR_MODEL_AR_URL": "https://mirror.example/ar.tar.bz2"},
                        capture_output=True, text=True).stdout.split()
check("a mirror set with PEAKCUT_ASR_MODEL_AR_URL is used, and still checked against the same fingerprint",
      mirror, ["https://mirror.example/ar.tar.bz2", fetch_model.MODELS["ar"][5]])
real_ar = fetch_model.MODELS["ar"]
# From here on the stand-in archive is "the real file": its fingerprint is the one expected.
fetch_model.MODELS["ar"] = real_ar[:5] + (hashlib.sha256(ARCHIVES["ar"]).hexdigest(),)
fetch_model.urllib.request.urlopen = fake_open
check("each language has its own folder", fetch_model.folder("ar") != fetch_model.folder("en"), True)
check("nothing is here to begin with", (fetch_model.status("en"), fetch_model.status("ar")), ("missing", "missing"))

# ---- Arabic is never downloaded unless someone asks
try:
    fetch_model.ensure("ar", start=False)
    said = ""
except RuntimeError as e:
    said = str(e)
check("a video needing Arabic says what to do instead of downloading", ("Speech models" in said, downloads), (True, []))
try:
    transcribe._new("ar")
    said = ""
except RuntimeError as e:
    said = str(e)
check("...and so does loading the model for transcribing", ("Speech models" in said, downloads), (True, []))

# ---- the routes: list, download, remove
r = c.get("/api/speech").json()["models"]
check("the page lists both languages with their size", [(m["lang"], m["state"], m["size_mb"] > 0) for m in r],
      [("en", "missing", True), ("ar", "missing", True), ("te", "missing", True)])
check("an unknown language is refused", c.post("/api/speech/xx", headers=ORIGIN).status_code, 400)
check("another website cannot start a download", c.post("/api/speech/ar", headers={"Origin": "https://evil.example"}).status_code, 403)
check("...and nothing was downloaded", downloads, [])
tampered.add("ar")         # the file at the address was changed: it must not be unpacked
try:
    fetch_model.ensure("ar")
    said = ""
except RuntimeError as e:
    said = str(e)
check("a downloaded file with the wrong fingerprint is refused, in plain words",
      ("not the one it expects" in said and "Nothing was unpacked" in said, fetch_model.ready("ar")), (True, False))
check("...it says which fingerprint it got and which it expected", fetch_model.MODELS["ar"][5] in said and "SHA-256" in said, True)
check("...the reason is shown on the Speech models page", "not the expected one" in fetch_model.state["ar"]["error"], True)
check("...and nothing is left behind", sorted(p.name for p in config.MODELS_DIR.iterdir()) if config.MODELS_DIR.exists() else [], [])
tampered.clear()
downloads.clear()
check("the owner can start the Arabic download", c.post("/api/speech/ar", headers=ORIGIN).status_code, 200)
for _ in range(100):
    if fetch_model.status("ar") == "ready" and not fetch_model.state["ar"]["doing"]:   # ready, and tidied up after
        break
    time.sleep(0.05)
check("Arabic arrives whole, in its own folder", (fetch_model.ready("ar"), sorted(p.name for p in fetch_model.folder("ar").iterdir())),
      (True, ["decoder.int8.onnx", "encoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]))
check("English was not touched", fetch_model.ready("en"), False)
check("nothing is left over from the download", sorted(p.name for p in config.MODELS_DIR.iterdir()), [fetch_model.MODELS["ar"][1]])
check("the status tells every page Arabic is ready", c.get("/api/status").json()["speech"]["ar"]["state"], "ready")
check("asking again downloads nothing more", (c.post("/api/speech/ar", headers=ORIGIN).status_code, len(downloads)), (200, 1))
check("English can't be removed", c.delete("/api/speech/en", headers=ORIGIN).status_code, 400)

transcribe._pool("ar").made += 1                  # pretend a video is transcribing in Arabic right now
check("a model in use is not removed", (c.delete("/api/speech/ar", headers=ORIGIN).status_code, fetch_model.ready("ar")), (409, True))
transcribe._pool("ar").made -= 1
check("Arabic can be removed when nothing uses it", (c.delete("/api/speech/ar", headers=ORIGIN).status_code, fetch_model.folder("ar").exists()), (200, False))

# ---- choosing the language
check("a video can be marked as Arabic", jobs.clean_options({"lang": "ar"}), {"lang": "ar"})
check("an unknown language becomes English", jobs.clean_options({"lang": "xx"}), {"lang": "en"})
check("videos are English unless chosen", jobs.DEFAULTS["lang"], "en")
check("a creator can speak Arabic", creators._clean({"lang": "ar"}), {"lang": "ar"})
check("...but not a made-up language", creators._clean({"lang": "<b>"}), {"lang": "en"})
r = c.post("/api/creators", json={"name": "Arabic speaker"}, headers=ORIGIN)
cid = r.json()["id"]
c.put(f"/api/creators/{cid}", json={"lang": "ar"}, headers=ORIGIN)
from studio import auth, ctx  # noqa: E402
with ctx.as_user(auth.local_user().id):
    cr = creators.get(cid)
    check("the creator's language is kept", cr.get("lang"), "ar")
    try:
        live.start_session(cr, "https://www.twitch.tv/someone")
        said = ""
    except ValueError as e:
        said = str(e)
    check("recording an Arabic creator without the model says what to do", "Speech models" in said, True)

# ---- Telugu: sideloaded, so there is nothing to download from until an address is set
check("Telugu has no address of its own", (fetch_model.MODELS["te"][2], fetch_model.available("te")), ("", False))
check("...and its credit names AI4Bharat and the MIT licence", fetch_model.MODELS["te"][4], lambda s: "AI4Bharat" in s and "MIT" in s)
check("the page says Telugu can't be downloaded, but Arabic can",
      [(m["lang"], m["available"]) for m in c.get("/api/speech").json()["models"]], [("en", True), ("ar", True), ("te", False)])
check("...and so does every page's status", c.get("/api/status").json()["speech"]["te"]["available"], False)
before = len(downloads)
r = c.post("/api/speech/te", headers=ORIGIN)
check("asking to download Telugu says how to add it by hand, and downloads nothing",
      (r.status_code, "PEAKCUT_ASR_MODEL_TE_URL" in r.json().get("detail", ""), len(downloads) - before), (400, True, 0))
check("...the reason stays on the Speech models page", "added by hand" in fetch_model.state["te"]["error"], True)
try:
    fetch_model.ensure("te", start=False)
    said = ""
except RuntimeError as e:
    said = str(e)
check("a Telugu video without the model says how to add it", "PEAKCUT_ASR_MODEL_TE_URL" in said and "Videos in Telugu" in said, True)
check("a video can be marked as Telugu", jobs.clean_options({"lang": "te"}), {"lang": "te"})
check("a creator can speak Telugu", creators._clean({"lang": "te"}), {"lang": "te"})

# a folder put in place by hand is used as it is: no address needed
te_dir = fetch_model.folder("te")
te_dir.mkdir(parents=True)
for n in ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"):
    (te_dir / n).write_bytes(b"model")
check("a Telugu folder copied into the models folder is ready", (fetch_model.ready("te"), fetch_model.available("te"), fetch_model.status("te")),
      (True, True, "ready"))
check("...and can be removed like any other", (c.delete("/api/speech/te", headers=ORIGIN).status_code, te_dir.exists()), (200, False))

# the archive given as a path: in .env, or once on the command line. Each run has its own empty data folder.
te_tar = Path(tempfile.mkdtemp(prefix="pc-te-")) / "telugu.tar.bz2"
te_tar.write_bytes(ARCHIVES["te"])
te_sha = hashlib.sha256(ARCHIVES["te"]).hexdigest()


def side(code, **env):
    data = tempfile.mkdtemp(prefix="pc-side-")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PEAKCUT_DATA": data, "PEAKCUT_FETCH_MODEL": "0", **env})
    shutil.rmtree(data, ignore_errors=True)
    return "\n".join(x for x in (out.stdout + out.stderr).splitlines() if x.strip() and "speech model" not in x)


got = side("from studio import fetch_model as f; print(f.MODELS['te'][2].startswith('file:'), f.available('te')); "
           "f.ensure('te'); print(f.ready('te'), sorted(p.name for p in f.folder('te').iterdir()))",
           PEAKCUT_ASR_MODEL_TE_URL=str(te_tar), PEAKCUT_ASR_MODEL_TE_SHA256=te_sha)
check("a path in PEAKCUT_ASR_MODEL_TE_URL is read as a file, checked, and unpacked",
      got.splitlines(), ["True True", "True ['decoder.int8.onnx', 'encoder.int8.onnx', 'joiner.int8.onnx', 'tokens.txt']"])
got = side("from studio import fetch_model as f\ntry:\n f.ensure('te')\nexcept RuntimeError as e:\n print('refused', f.ready('te'))",
           PEAKCUT_ASR_MODEL_TE_URL=str(te_tar), PEAKCUT_ASR_MODEL_TE_SHA256="0" * 64)
check("...a sideloaded archive with the wrong fingerprint is refused", got, "refused False")
got = side("import sys; from studio import fetch_model as f; sys.argv = ['x', 'te', sys.argv[1]]; f.main(); print(f.ready('te'))"
           .replace("sys.argv[1]", repr(str(te_tar))))
check("python -m studio.fetch_model te <archive> sideloads it", got.splitlines()[-1], "True")
got = side("import sys; from studio import fetch_model as f; sys.argv = ['x', 'te', 'no/such/file.tar.bz2']; f.main()")
check("...and a wrong path says so", got, lambda s: "no such file" in s.lower() or "There is no file" in s)
shutil.rmtree(te_tar.parent, ignore_errors=True)

# ---- Telugu words: vowel signs are part of the letter, never dropped
tokens = ["▁నే", "ను", "▁కొ", "త్త", "▁వీడియో", "▁చే", "స్తు", "న్నా", "ను", ".", "▁ok"]
words = transcribe._words(tokens, [i * 0.1 for i in range(len(tokens))], 0, 32000)
check("Telugu pieces join into whole words, with their vowel signs", [w["w"] for w in words],
      ["నేను", "కొత్త", "వీడియో", "చేస్తున్నాను.", "ok"])
check("live word matching keeps Telugu vowel signs (kotta is not katata)", (live._plain("కొత్త!"), live._plain("కత")), ("కొత్త", "కత"))
from studio import account  # noqa: E402
check("hashtags and file names keep them too",
      (jobs._tags(["#తెలుగు", "#Telugu_Vlogs"]), account.clip_title_name({"title": "కొత్త వీడియో!"})),
      (["తెలుగు", "Telugu_Vlogs"], "కొత్త వీడియో"))

# ---- Arabic words
tokens = ["▁ال", "ك", "ت", "ا", "بُ", "▁جـ", "ميل", "،", "▁ok"]
words = transcribe._words(tokens, [0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 1.0], 0, 32000)
check("Arabic pieces join into words, vowel marks and the stretching line removed, punctuation kept",
      [w["w"] for w in words], ["الكتاب", "جميل،", "ok"])
check("live word matching works in Arabic letters", (live._plain("الكتابُ"), live._plain("Clip-That!")), ("الكتاب", "clipthat"))

from studio import roman  # noqa: E402
check("Arabic without the AI is spelled in Roman letters the caption font can draw, hamza and commas too",
      roman.to_roman("قابلت نوران أنا، إن شاء الله؟"), lambda t: not roman.OTHER_SCRIPT.search(t) and "," in t and "?" in t)

check("Telugu without the AI is spelled in Roman letters the caption font can draw",
      [roman.to_roman(t) for t in ("నేను చాలా బాగున్నాను", "కొత్త వీడియో", "అంటే", "౨౦౨౬ లో", "సబ్‌స్క్రైబ్ చేయండి")],
      ["nenu chala bagunnanu", "kotta video", "ante", "2026 lo", "subscribe cheyandi"])
check("...every bit of it drawable, and Telugu is known to need it",
      (roman.drawable(roman.to_roman("ఎందుకు రా బ్రో? శ్రీకాకుళం")), roman.needs_roman("తెలుగు"), roman.words([{"w": "నేను", "s": 0, "e": 1}])),
      (True, True, [{"w": "nenu", "s": 0, "e": 1}]))

# ---- the AI is told about English words in Arabic letters, only when the transcript is in Arabic letters
arabic = "[1] " + "مرحبا بكم في الحلقة الجديدة سبسكرايب " * 3
check("an Arabic transcript gets the note", brain.ARABIC_NOTE in brain._rules(15, 60, arabic), True)
check("an English one does not", brain.ARABIC_NOTE in brain._rules(15, 60, "[1] hello and welcome back " * 5), False)
telugu = "[1] " + "నేను కొత్త వీడియో చేస్తున్నాను సబ్‌స్క్రైబ్ " * 3
check("a Telugu transcript gets its own note, not the Arabic one",
      (brain.TELUGU_NOTE in brain._rules(15, 60, telugu), brain.ARABIC_NOTE in brain._rules(15, 60, telugu)), (True, False))
check("...and an English one gets neither", brain.TELUGU_NOTE in brain._rules(15, 60, "[1] hello and welcome back " * 5), False)

# ---- the second machine: never the wrong language's model
class Reply:
    def __init__(self, code, body):
        self.status_code, self.body = code, body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self.body


import httpx  # noqa: E402
real_post = httpx.post
piece = [transcribe.np.zeros(16000, dtype="float32")]
old = {"pieces": [{"tokens": ["▁hi"], "timestamps": [0.0]}]}
httpx.post = lambda *a, **k: Reply(200, old)               # an older machine: answers in English, says no language
try:
    transcribe._decode_remote(piece, "ar")
    got = "used"
except transcribe.RemoteLacks:
    got = "refused"
check("an older machine's English answer is not used for Arabic", got, "refused")
check("...but still used for English", transcribe._decode_remote(piece, "en"), [(["▁hi"], [0.0])])
httpx.post = lambda *a, **k: Reply(409, {})
try:
    transcribe._decode_remote(piece, "ar")
    got = "used"
except transcribe.RemoteLacks:
    got = "refused"
check("a machine without the Arabic model says so", got, "refused")
httpx.post = lambda *a, **k: Reply(200, dict(old, lang="ar"))
check("a machine with the Arabic model is used", transcribe._decode_remote(piece, "ar"), [(["▁hi"], [0.0])])
httpx.post = lambda *a, **k: Reply(200, dict(old, lang="ar"))
try:
    transcribe._decode_remote(piece, "te")
    got = "used"
except transcribe.RemoteLacks:
    got = "refused"
check("an Arabic answer is never used for Telugu", got, "refused")
httpx.post = real_post

print("ALL PASSED" if not fails else f"{len(fails)} failed")
shutil.rmtree(os.environ["PEAKCUT_DATA"], ignore_errors=True)
sys.exit(1 if fails else 0)
