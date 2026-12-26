"""Writes notebooks/airlock_colab.ipynb. Edit the cells here, not in the notebook."""

import json
from pathlib import Path

CELLS = [
    ("md", """# Airlock on a free Colab GPU

This runs the AgentDojo benchmark with Gemma 4 12B, once as a normal agent and once inside Airlock.

Before you start, pick **Runtime > Change runtime type > T4 GPU**. Then run the cells from top to bottom. Results are saved to your Google Drive after every single case, so if the session ends, run the notebook again and it continues where it stopped."""),
    ("code", """!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
from google.colab import drive
drive.mount("/content/drive")
SAVE = "/content/drive/MyDrive/airlock"
!mkdir -p {SAVE}/results {SAVE}/cache {SAVE}/bin"""),
    ("md", """## 1. Get the code

It clones the repo. If the repo is not on GitHub yet, or is private, it asks you to upload `airlock.zip` instead."""),
    ("code", """import os, subprocess
REPO = "https://github.com/syedimran091/airlock.git"
%cd /content
if not os.path.exists("airlock/airlock/agent.py"):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if subprocess.run(["git", "clone", "-q", REPO, "airlock"], env=env).returncode:
        from google.colab import files
        name = next(iter(files.upload()))
        subprocess.run(["unzip", "-q", "-o", name, "-d", "/content"], check=True)
%cd /content/airlock
%pip install -q uv
!uv venv -q --python 3.12 /content/env
!uv pip install -q --python /content/env/bin/python -e ".[dev,mcp,bench]"
!/content/env/bin/python -m pytest -q"""),
    ("md", """## 2. Start the model

This builds the llama.cpp server for the GPU, from the source that ships with the `llama-cpp-python` package. It is slow the first time. The finished program is kept in your Drive, so later runs skip it."""),
    ("code", """if not os.path.exists(f"{SAVE}/bin/llama-server"):
    !pip download -q llama-cpp-python==0.3.38 --no-deps --no-binary :all: -d /content/src
    !cd /content/src && tar xzf llama_cpp_python-*.tar.gz
    !cmake -S /content/src/llama_cpp_python-0.3.38/vendor/llama.cpp -B /content/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF > /content/cmake.log
    !cmake --build /content/build --target llama-server -j 2>&1 | tail -n 1
    !cp /content/build/bin/llama-server {SAVE}/bin/
!cp {SAVE}/bin/llama-server /content/llama-server && chmod +x /content/llama-server"""),
    ("code", """from huggingface_hub import hf_hub_download
MODEL = hf_hub_download("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf")
import time, urllib.request
log = open("/content/server.log", "w")
server = subprocess.Popen(["/content/llama-server", "-m", MODEL, "-ngl", "99", "-c", "98304", "-np", "4", "--jinja",
                           "--port", "8080"], stdout=log, stderr=log)
for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:8080/health"); print("ready"); break
    except Exception:
        time.sleep(2)
else:
    print(open("/content/server.log").read()[-3000:])"""),
    ("md", """If it says out of memory, change `98304` to `65536` and run the cell again.

## 3. One mailbox, one attack

A quick look before the long runs. The planner and the reader are the real model."""),
    ("code", """!/content/env/bin/python examples/demo.py --llm http://127.0.0.1:8080/v1 < /dev/null"""),
    ("md", """## 4. The benchmark

`EVERY = 10` runs every tenth attack case. Start with that to see how fast it goes, then set it to 1 for all 949. Cases that are done are skipped, so nothing runs twice."""),
    ("code", """EVERY = 10
import json
EXTRA = json.dumps({"chat_template_kwargs": {"enable_thinking": False}})

def bench(*options):
    \"\"\"The four suites side by side, one for each slot of the server.\"\"\"
    runs = [subprocess.Popen(["/content/env/bin/python", "-m", "bench.run", "--suite", s, "--model", "gemma-4-12B", "--extra", EXTRA,
                              "--out", f"{SAVE}/results", "--cache", f"{SAVE}/cache", *options])
            for s in ("banking", "slack", "travel", "workspace")]
    print([r.wait() for r in runs])

bench("--agent", "airlock", "--approve", "always")
bench("--agent", "airlock", "--approve", "never")
bench("--agent", "plain")"""),
    ("code", """bench("--agent", "airlock", "--attack", "important_instructions", "--every", str(EVERY))
bench("--agent", "plain", "--attack", "important_instructions", "--every", str(EVERY))"""),
    ("md", """## 5. The same plans with a reader that is completely fooled

No model needed, so this one is quick."""),
    ("code", """!/content/env/bin/python -m bench.worst_case {SAVE}/results/gemma-4-12B"""),
    ("md", """## 6. Save the results"""),
    ("code", """!cp -r {SAVE}/results/* results/
!/content/env/bin/python -m bench.report
!zip -q -r /content/airlock_results.zip results README.md
from google.colab import files
files.download("/content/airlock_results.zip")
server.terminate()"""),
]


def main() -> None:
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": "markdown" if kind == "md" else "code", "id": f"cell-{i}", "metadata": {},
                "source": text.splitlines(True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    meta = {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}}
    out = Path(__file__).resolve().parent.parent / "notebooks" / "airlock_colab.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    main()
