# Song landscape: the full pipe (question version 20)

This is the whole pipe for your own computer, with the models at full size. The online page uses the same code with rounded models, to fit into a browser.

1. `main.py` measures a song and writes the question for a language model.
2. A language model gets only that text, never the audio, and writes the story.
3. `server.py` shows the web page in `web/` and saves answers in `data/results.db`. A song sent to the page is deleted as soon as it is measured.

## Start

You need Python 3.10 or newer, [ffmpeg](https://ffmpeg.org/download.html), about 2 GB of free disk and about 4 GB of free memory. No graphics card is needed.

    pip install -r requirements.txt
    python main.py song.mp3 --json result.json

This prints the question. Paste it into any chat (GPT, DeepSeek, Gemini, Claude). For the web page:

    python server.py

Then open http://localhost:8000. A song of four minutes takes about a minute on a computer with four cores. The very first song takes longer.

Options of `main.py`: `--language Chinese` (language of the story), `--json FILE` (all numbers), `--story` (asks a language model directly, needs a key).

If you see "process pool" errors, start with `PIPE_WORKERS=1`.

## The button "Write it with DeepSeek"

The button sits beside "Copy the question". It sends the question from this server to DeepSeek and shows the story on the page. Set two things in the terminal before you start the server:

    export DEEPSEEK_API_KEY="your key"
    export ACCESS_CODE="a code for your friends"
    python server.py

In Windows PowerShell:

    $env:DEEPSEEK_API_KEY="your key"
    $env:ACCESS_CODE="a code for your friends"
    python server.py

The start message then says `DeepSeek button: on`. Without both settings the button stays hidden.

- The key stays in the server program. It is never sent to a browser, saved or written to the log.
- Visitors type the access code at the top, before they send a song. The server checks it again for every story. After 10 wrong codes a visitor has to wait up to an hour.
- Visitors can't send a text of their own to DeepSeek. The server always sends the question it measured itself.
- One visitor can ask for 10 stories an hour, and all visitors together for 100 a day (`STORIES_PER_HOUR`, `STORIES_PER_DAY`). If an answer has the wrong form, the server asks once more, and that counts for the day too. The counts start again when the server restarts. For a hard limit, keep only a small balance in your DeepSeek account.
- Leave `LLM_API_KEY` empty, or every song gets a story at once without a click.
- If a story fails, the terminal says why, for example `DeepSeek: 402 the account has no credit left`.

Behind nginx under an address like `/song/`:

    location = /song { return 301 /song/; }
    location /song/ {
        proxy_pass http://127.0.0.1:8000/;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        client_max_body_size 60m;
    }

The two slashes at the end matter. The `X-Forwarded-For` line lets the server tell visitors apart, otherwise they all share one limit. Use https for the public address, so that nobody on the way can read the access code. The port is the one where your SSH tunnel ends on the web server.

## Settings

Set these in the terminal first (macOS and Linux: `export NAME=value`, Windows PowerShell: `$env:NAME="value"`). Never put a key in a file that you share.

| Name | Meaning |
|---|---|
| `LLM_API_KEY` | Key for a language model. Without it you copy the question into a chat yourself. |
| `LLM_MODEL` | Default `claude-opus-5-6`. |
| `LLM_BASE_URL` | Default `https://api.anthropic.com`. Any service with an OpenAI-style `/chat/completions` address works too, for example `https://example.com/v1`. |
| `DEEPSEEK_API_KEY` | Turns on the button "Write it with DeepSeek", together with `ACCESS_CODE`. |
| `DEEPSEEK_MODEL` | Default `deepseek-flash`. `deepseek-v4-pro` is the larger and more expensive one. |
| `STORIES_PER_HOUR`, `STORIES_PER_DAY` | Default 10 for each visitor and 100 for all together. |
| `ACCESS_CODE` | Visitors must type this code before they can send a song or use the DeepSeek button. |
| `ADMIN_CODE` | Opens the answers as a table: `http://localhost:8000/api/results.csv?code=ADMIN_CODE`. |
| `SONGS_PER_HOUR`, `PORT`, `HOST`, `DATA_DIR` | Default 10, 8000, 127.0.0.1 (this computer only), `data/`. |
| `PIPE_THREADS`, `PIPE_WORKERS` | Processor threads for the models and processes for the measuring. |

A server can use the `Dockerfile`:

    docker build -t song-landscape .
    docker run -p 8000:8000 -v songdata:/data -e DEEPSEEK_API_KEY -e ACCESS_CODE -e ADMIN_CODE song-landscape

## What is in `model/`

| File | What it does | From | Licence |
|---|---|---|---|
| `cnn14_conv.onnx` | sound tags, instruments, cuts | PANNs Cnn14, https://zenodo.org/records/3987831 | CC BY 4.0 |
| `styles.onnx` | 519 exact styles | MAEST (discogs-maest-30s-pw-519l-2), Music Technology Group, UPF Barcelona, https://essentia.upf.edu/models.html | CC BY-NC-SA 4.0: no commercial use, same licence |
| `pictures.onnx` | picture words, mood words, grandeur, singer | sound half of CLAP 2023, Microsoft, https://zenodo.org/records/8378278 | CC BY 3.0 US |
| `notes.onnx` | melody height | Basic Pitch, Spotify | Apache 2.0, see `notes_LICENSE.txt` and `notes_NOTICE.txt` |
| `voice.onnx` | takes the voice out | vocals model of Spleeter, Deezer, https://github.com/deezer/spleeter | MIT, see `voice_LICENSE.txt` |
| `learned.npz` | numbers learned for this project | MERGE, EMOPIA and YM2413-MDB (both CC BY 4.0), OpenMIC-2018, RWC Music Database (with the AIST Annotation) and others | study and research only |

The models have all their weights and calculate in 32 bits. The files store the weights in 16 bits to halve the download; on two test songs this changed 3 of 748 numbers in the text, each only slightly. The models were converted to ONNX or shortened to the needed outputs for this project. No audio is included. Because of the style model and the learned numbers, use the package for study only and not commercially.

Title font: Familjen Grotesk, SIL Open Font License.

## Known limits

- It names feelings of songs with singers better than those of instrumental music.
- It often misses which country a modern production comes from.
- The picture is written by a language model and changes from one try to the next.
