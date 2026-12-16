# Demo

A scripted walkthrough of the main features on the CC0 [demo manual](../examples/README.md). It
uses the running application, so the same script serves as a demo and as an end-to-end check
of an installation. [`examples/demo.py`](../examples/demo.py) drives the UI in a browser:

1. Imports `examples/ap-20-air-purifier-manual.pdf` (skipped if it is already in the list) and
   selects only this document for search.
2. Asks four questions and checks each answer on the page:

   | Question | Shows | Checked |
   | --- | --- | --- |
   | How do I replace the filter? | A procedure from running text | verified answer, mentions `F-20`, `rear cover` and `Timer`, cites PDF page 4 |
   | What is the noise level of the AP-20 Plus at speed 3? | A value from a table that compares two models | verified answer with `50 dB`, cites PDF page 5 |
   | Wie schwer ist der AP-20 Plus? | A German question about an English manual | verified answer with `4.6 kg` or `4,6 kg`, cites PDF page 5 |
   | How much does the AP-20 Plus cost? | A knowledge gap | no answer and no sources |

The checks look for key values and the cited page, not for a complete answer. The script
expands the cited source on the expected page, so the passage can be compared with the answer
in the browser. Expected answers are in [examples/README.md](../examples/README.md).

## Running the Demo

Set up the application and download the models as described in [setup.md](setup.md). The
script uses an installed Chrome, or a browser installed with
`uv run playwright install chromium`.

1. Start Qdrant and Ollama, then the API and the UI, each in its own terminal (see
   [Starting the API and the UI](setup.md#starting-the-api-and-the-ui)).
2. In a third terminal, run from the project folder:

   ```powershell
   uv run python examples/demo.py
   ```

   It prints one line per step and ends with `Demo passed.` (exit code 0) or
   `Demo failed: see the checks above.` (exit code 1) with the reason below each failed
   question. Add `--headed` to watch the browser, `--ui-url` if the UI does not run at
   `http://localhost:8501`, and `--timeout` (seconds, default 300) for a slow first import or
   model load.

The demo also works with other documents already imported; it searches only the demo manual.
To keep it apart from your own documents, start the API with separate storage. In PowerShell,
set these variables in the API terminal before starting it (all three together, as explained in
[setup.md](setup.md#re-importing-documents-after-the-hybrid-search-update)):

```powershell
$env:DOCUGRAPH_DATA_DIR = "data/demo"
$env:DOCUGRAPH_DATABASE_URL = "sqlite:///data/demo/docugraph.sqlite3"
$env:DOCUGRAPH_QDRANT_COLLECTION = "chunks-demo"
uv run uvicorn docugraph.api.app:app
```

On Linux, use `export DOCUGRAPH_DATA_DIR=data/demo` and so on (see
[setup.md](setup.md#on-linux)).

Answers come from a local model and can change with its build (see
[models.md](models.md#build-history)) or the Ollama version, so a failed check can mean a changed
answer as well as a broken installation. Read the answer in the browser before deciding.

## Recording the Demo Clip

```powershell
uv run python examples/demo.py --record work/demo-video
```

This runs the same demo with a caption bar for each step, types the questions visibly and
keeps each answer on screen for 4 seconds (`--pause`), the second half with the cited passage
open. Playwright saves a silent 1280 × 800 WebM video in the given folder; the reference
recording takes about one minute, including a 10-second import. For a clip that plays
everywhere, convert it to MP4 with [ffmpeg](https://ffmpeg.org/):

```powershell
ffmpeg -i work/demo-video/<name>.webm -c:v libx264 -pix_fmt yuv420p -movflags +faststart -an docugraph-demo.mp4
```

Record with separate storage (above), so the document list shows only the demo manual. The
published clip [docugraph-demo.mp4](media/docugraph-demo.mp4) (56 s, 1.4 MB) was recorded this
way on 2026-12-15 with Ollama 0.40.22 and answer-model build `d8b0f5e9760c…`. Replace it only
when the UI changes visibly: every version stays in the Git history. The README plays a copy
uploaded to GitHub (a URL on its own line), because GitHub does not play videos from repository
files; after replacing the clip, upload the new one in an issue and update that URL.
