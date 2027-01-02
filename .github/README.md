# DREN

DREN is a Python and Qt desktop app for running AI agents and inspecting language models. Chat with a local model or a connected provider, give a task to a team in **Agent Swarm**, and follow the tools each agent uses. **Model Insights** lets you inspect tensors and token probabilities for compatible models.

[Try in browser](https://huggingface.co/spaces/drenlabs/inside-a-4b-neural-network) · [Download DREN](https://drenlabs.github.io/#downloads) · [Setup guide](https://drenlabs.github.io/assets/documentation.html#install) · [Release history](../RELEASES.md) · [Contribute](../CONTRIBUTING.md)

## Your first local project

[Open Orbit](https://drenlabs.github.io/orbit.html) and try the arrows and bookmark. All three are wired wrong. Replay a single agent and a four-agent team fixing them with the same local Qwen3 4B model. Both passed. Open **Run details** to inspect each proposed change and the cost of coordination.

- **With the 2.68.47 download**, choose **Try your own model** in Orbit, paste the task into DREN Chat, then paste the JSON reply back into Orbit. No tools or file access are needed.
- **Running this source checkout**, select a local Ollama model in Chat and choose **+ → Fix a sample website…**. Run one agent or four to test your model directly. The sample sends only the bundled task and the team's proposed bindings to the local model. No Chat history or API account is used.

[Inspect a 4B model](https://huggingface.co/spaces/drenlabs/inside-a-4b-neural-network) to see how one word changes the recorded prediction and layer activations. You can also inspect the underlying weights. Both demos work without an account.

Browse [application commits](https://github.com/drenlabs/DREN/commits/main/), compare [2.68.46 with 2.68.47](https://github.com/drenlabs/DREN/compare/v2.68.46-beta.1...v2.68.47-beta.1), or [open a pull request](https://github.com/drenlabs/DREN/compare). The first four versions were imported from the published source archives. Each import shows the changes since the previous public beta.

## Run from source

The latest release is the [2.68.47 public beta](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.47-beta.1). Use Git and standard 64-bit CPython 3.11–3.14 with pip and venv. The first install needs internet access. You can open the desktop without a model or API account.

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

Run `python -B -m unittest test_orbit_project` in your activated virtual environment for the offline Orbit checks. They cover model selection, the shared output budget, isolation of each role and cancellation.

Run the [offline desktop check](../packaging/smoke_desktop.py) with the same environment you created above. On Linux and macOS, run `.venv/bin/python -B packaging/smoke_desktop.py`. On Windows, run `.\.venv\Scripts\python.exe -B packaging\smoke_desktop.py`. It checks startup, navigation, the chat composer, icons, and PDF and image support without calling a model.

[Report a reproducible issue](https://github.com/drenlabs/DREN/issues) or follow the [contribution guide](../CONTRIBUTING.md) to propose a fix. The [release README](../README.md) covers optional runtimes, platform limitations and data sharing.

## License

Copyright © 2026 DREN contributors. DREN is licensed under [GPL-3.0-only](../LICENSE). Dependencies and model weights have their own licenses.
