# SimpleVoice
A really simple api for doing speech-to-text and text-to-speech
# How to use
SimpleVoice can be ran manually, or via the provided docker image. Inital run may take several minutes as moonshine downloads required assets. Once it's running, the endpoints of note are:
* `/speech` Takes a .wav file and converts it to text that is then returned in a json object in the format `{"generated_text": generated_text}`
* `/text` Takes `text` and an optional `voice` query parameter, and returns a .wav file of the selected voice speaking the text
* `/voices` Returns the supported English voice IDs as `{"present": [...], "downloadable": [...]}`. Both arrays contain supported IDs; `present` voices are already available locally, while `downloadable` voices are fetched automatically when first selected.

The default voice for `/text` remains `zipvoice_new_zealand_female`. To select a different voice, send an ID from either `/voices` array, for example:

```sh
curl -X POST --get \
  --data-urlencode "text=Hello from SimpleVoice" \
  --data-urlencode "voice=kokoro_af_heart" \
  http://localhost:8000/text --output speech.wav
```

An unsupported `voice` ID returns HTTP `422`. Omitting `voice` preserves the default voice and existing `/text` behavior.
# Concurrency
Model inference runs in worker threads, so slow requests don't block the event loop or lightweight endpoints such as `/ping`. The Moonshine models are not assumed to be thread-safe, so calls to each model (transcriber and text-to-speech) are serialised with a lock: concurrent `/speech` requests are processed one at a time, as are concurrent `/text` requests, while a `/speech` and a `/text` request may run in parallel.
# Tests
With Python 3.14 and [uv](https://docs.astral.sh/uv/) installed, run:

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

The tests mock Moonshine initialization and inference, so they do not download or load model assets.
# Please note
Moonshine assets are cached by Moonshine after they are downloaded.