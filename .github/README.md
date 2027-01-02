# DREN

DREN is a desktop app for running agents, inspecting weights and fine-tuning language models. Use a local model or connect a provider.

[Download DREN](https://drenlabs.github.io/#downloads) · [Setup guide](https://drenlabs.github.io/assets/documentation.html#install) · [Release history](../RELEASES.md) · [Contribute](../CONTRIBUTING.md)

[Inspect Qwen3 4B](https://huggingface.co/spaces/drenlabs/inside-a-4b-neural-network) to see how a word changes the next prediction, or [open Orbit](https://drenlabs.github.io/orbit.html) to watch one agent and a team of four fix the same three buttons.

## Orbit with your own model

- **With the 2.68.47 download**, select **Try your own model** in Orbit. Copy the task into a new local DREN chat with tools off, then paste the JSON reply back into Orbit.
- **From source**, select a local Ollama model in Chat and choose **+ → Fix a sample website…**. The project runs locally without your chat history.

## Run from source

The latest release is the [2.68.47 public beta](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.47-beta.1). To run the Qt app from source, use Git and 64-bit CPython 3.11–3.14 with pip and venv. The first install needs internet access. You can open the desktop without a model or API account.

```sh
git clone https://github.com/drenlabs/DREN.git
cd DREN
```

**Linux and macOS**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -B app.py
```

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe -B app.py
```

Replace `-3.13` with your installed Python version. For a first conversation, open **Chat → Add model**. Choose an installed Ollama model or configure a provider. Check the selected tools and sharing settings before sending a message. Model weights and training dependencies are separate downloads.

## Follow a request through the code

| Start here | What to look for |
| --- | --- |
| [app.py](../app.py) | Desktop startup and workspace navigation |
| [orbit_project.py](../orbit_project.py) and [orbit.html](../orbit.html) | How the sample website tests a local repair and replays the recorded runs |
| [chat_view.py](../chat_view.py) and [chat_backend.py](../chat_backend.py) | How the composer submits a turn and receives responses |
| [harness_dispatch.py](../harness_dispatch.py) and [harness_inspector.py](../harness_inspector.py) | How DREN builds a model request and shows its diagnostics |
| [swarm_engine.py](../swarm_engine.py) and [swarm_capacity.py](../swarm_capacity.py) | How agents coordinate and share available resources |
| [local_browser.py](../local_browser.py) and [browser_pointer.py](../browser_pointer.py) | The shared browser and its in-page pointer |
| [packaging/public_files.py](../packaging/public_files.py) | Which files ship in each public package |

## Test and contribute

[Browse commits](https://github.com/drenlabs/DREN/commits/main/) or [compare 2.68.46 and 2.68.47](https://github.com/drenlabs/DREN/compare/v2.68.46-beta.1...v2.68.47-beta.1). The first four versions came from published source archives, one commit per beta.

Run `python -B -m unittest test_orbit_project` in your activated virtual environment for the offline Orbit checks. They cover model selection, the shared output budget, isolation of each role and cancellation.

Run the [offline desktop check](../packaging/smoke_desktop.py) with the same environment you created above. On Linux and macOS, run `.venv/bin/python -B packaging/smoke_desktop.py`. On Windows, run `.\.venv\Scripts\python.exe -B packaging\smoke_desktop.py`. It checks startup, navigation, the chat composer, icons, and PDF and image support without calling a model.

[Report a reproducible issue](https://github.com/drenlabs/DREN/issues) or follow the [contribution guide](../CONTRIBUTING.md) to [open a pull request](https://github.com/drenlabs/DREN/compare). The [release README](../README.md) covers optional runtimes, platform limitations and data sharing.

## License

Copyright © 2026 DREN contributors. DREN is licensed under [GPL-3.0-only](../LICENSE). Dependencies and model weights have their own licenses.
