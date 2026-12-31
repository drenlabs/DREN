# DREN 2.68.46

DREN is an open-source desktop app for running AI agents and studying language models. Open Chat to connect a model. Use the + menu to create an Agent Swarm, review its tools in Harness Inspector, or open Model Insights to inspect tensors and token probabilities. Training and model inspection require compatible model files and separate worker dependencies.

[Downloads and setup](https://drenlabs.github.io/#downloads) · [Documentation](https://drenlabs.github.io/assets/documentation.html) · [Support](https://discord.gg/EWHa7p6uqk)

## Install the public beta

Use standard 64-bit CPython 3.11–3.14 with pip and venv. Setup downloads the desktop dependencies pinned in requirements.txt. Keep Python installed. No accounts, model weights or training runtimes are included.

- **Windows x64** — Extract the Windows ZIP to a short writable folder. Open DREN.cmd on first use and for subsequent launches. Use DREN-debug.cmd for startup errors.
- **macOS 13 or later, Apple silicon** — Install arm64 Python. Extract the Mac ZIP and open Install DREN.command. Start DREN Public.app from your user Applications folder after installation.
- **Linux x86-64** — Extract the Linux archive to a permanent directory. Run `./install-linux.sh` there as your regular user. Open DREN (Public Beta) or run `./run-linux.sh`. Leave that folder in place.

These packages are unsigned. Windows and macOS still need native testing. If your system blocks setup, keep its security controls enabled and report the error. The public beta uses a separate profile. Close DREN before updating. Keep the previous folder until the new version works for you.

## New in this build

Chat and Agent Swarm show the active command, elapsed time and the latest available output. Expand a completed command to see its details. Replies support larger headings and nested lists.

When monitoring a job, the model can choose **Sleep** between checks. **Wake now** resumes the turn early. **Stop** ends the wait and leaves independent jobs running. Keep DREN open. Local training may prevent a model from using the same GPU.

For supported local models, **Auto-Update Context** can grow the context window as a conversation gets longer. Turn it off to keep a manual context size. Model and hardware limits still apply.

## Connect a model

Start Ollama with an installed model or configure a provider through Add model. For local Ollama the default endpoint is http://127.0.0.1:11434. Select a model in Chat. For a custom API, choose **Memory → Used in chat → Start external chat** before sending. You can keep a draft in an empty chat. Review it and press Send after approval. Automatic recall stays off. Review tool permissions for each session. Hosted providers can receive your prompts and any files or screen text you share.

In **Chat**, open **+ → Subagents**. **Follow Chat** lets the selected model decide when to delegate and uses that same model for each subtask. Choose one or more models to restrict the available helpers, or choose **Off** to work without them. The default limit is four subagents per message, shared across two levels. Off and the per-message limit are saved with the conversation. Review external helpers again after restarting. A helper receives its assignment and the main model keeps your question when it reads the report. Selecting another provider may send task content to it and incur additional charges.

Chat and Agent Swarm let the selected model request public sources when it needs evidence. Review the search permissions for each session. Web searches can send a query to Mwmbl. Paper searches also use Crossref. A request to read a named website can contact that site directly.

Full access lets the model use the tools you enable. Review commands and note sharing before granting access. Project and personal notes require a compatible shared context service. System package installation on supported Linux systems uses PackageKit and the system's authentication prompt. It requires the system PyGObject and PackageKitGlib bindings. The default Linux environment is isolated. Use the optional --live setup to expose system bindings if the Live dependencies are installed.

**Settings → Share daily activity** is off by default. If you opt in, on days you use DREN the app sends only the text `app_active` to DREN Labs through Google Apps Script, at most once per profile per UTC day. Google receives connection details such as your IP address. This count includes no chats, model names or persistent IDs. You can turn it off in Settings at any time.

For native checkpoints configure a separate Python environment with PyTorch, Transformers, Accelerate and safetensors. Set the worker interpreter and checkpoint in local hardware settings or runtime.json. Some training features require compatible NVIDIA hardware and additional packages such as PEFT. Model licenses and hardware requirements vary.

DREN Live is experimental. Linux desktop sharing needs a compatible desktop portal, PipeWire, system PyGObject and GStreamer with video support. Use `./install-linux.sh --live` with the matching system Python. macOS offers view-only Guide. Live desktop sharing is unavailable on Windows. Voice input needs a microphone, Vosk and a speech model.

## Run from source

Extract the source ZIP, create a fresh Python virtual environment, activate it and run these commands from the extracted directory.

```sh
python -m pip install --only-binary=:all: -r requirements.txt
python -B app.py
```

To test the interface offline run `python -B packaging/smoke_desktop.py --screenshot smoke.png`. To rebuild the setup archives on Linux run `python3 -B packaging/public_release.py --output dist`. The build includes only files listed in packaging/public_files.py. Each archive has a RELEASE-MANIFEST.json. Compare its archive checksum with SHA256SUMS.txt before extracting.

## Research and licensing

Read the [published studies and evaluation data](https://drenlabs.github.io/#research). Experimental training implementations used for those studies are outside this release.

DREN is licensed under GPL-3.0-only. See LICENSE. Third-party dependencies installed separately are distributed under their own licenses.
