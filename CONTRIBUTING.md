# Contributing to DREN

## Report a problem

Search [existing issues](https://github.com/drenlabs/DREN/issues) first. For a new report, include the DREN version or commit, operating system, Python version, and the smallest sequence that reproduces the problem. State what you expected and what happened. For a model-dependent bug, name the runtime and model if you can do so safely.

Use a disposable session and a small synthetic example. Remove account information, API keys, personal paths, private prompts, and model data from screenshots and logs. Keep sensitive security details out of public issues.

## Test a change

1. Fork this repository and clone your fork. Create a branch with a descriptive name.
2. Follow [Run from source](.github/README.md#run-from-source) to create a virtual environment. Reproduce the issue before editing.
3. Keep the change focused. Add a small regression check or describe a repeatable manual test. Exercise cancellation or failure when those paths are affected.
4. Run the desktop check from the repository root and review the files you are about to commit.

On Linux and macOS use the following commands.

```sh
.venv/bin/python -B packaging/smoke_desktop.py --screenshot smoke.png
git diff --check
git status --short
```

On Windows PowerShell use the following commands.

```powershell
.\.venv\Scripts\python.exe -B packaging\smoke_desktop.py --screenshot smoke.png
git diff --check
git status --short
```

The smoke check uses temporary application state and an offscreen display. A passing run prints `"verified": true`. Inspect the screenshot for layout changes. Test model-dependent changes separately with a local fixture or a model you have permission to use. Describe which checks you actually ran.

## Submit a pull request

Open a pull request against `main`. Explain the user-visible problem, describe the fix, and include the commands and results that verify it. For interface changes, include a cropped screenshot with sample data. Identify any platform you could not test.

Keep credentials, chat histories, local settings, virtual environments, generated archives, and model files out of commits. Preserve the [GPL-3.0-only license](LICENSE) and existing copyright notices. Only submit work you can distribute under those terms.

## Package changes

The [public file list](packaging/public_files.py) determines which files ship. If you add a runtime module or asset, update that list and verify a clean build. Repository documentation stays outside the release payload. The root [manifest](RELEASE-MANIFEST.json) records the imported release. The packager creates a fresh manifest inside each new archive.

On Linux, use a separate output directory and run the following commands from the repository root.

```sh
.venv/bin/python -B packaging/public_release.py --output dist
(cd dist && sha256sum -c SHA256SUMS.txt)
```

For the original reference build and published checksums, see [Release history](RELEASES.md).
