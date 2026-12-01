# SimpleVoice
A really simple api for doing speech-to-text and text-to-speech
# How to use
SimpleVoice can be ran manually, or via the provided docker image. Inital run may take several minutes as moonshine downloads required assets. Once it's running, there are 2 endpoints of note:
* `/speech` Takes a .wav file and converts it to text that is then returned in a json object in the format `{"generated_text": generated_text}`
* `/text` Takes a query string of text, and returns a .wav file of a synthesised voice speaking it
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
This was a something I threw together very quickly, so there's no parameters to control the voice that's used. Likewise there's no caching on the moonshine assets.