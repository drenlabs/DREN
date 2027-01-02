# Public source history

The first four source commits import published snapshots from **2.68.33** through **2.68.46**. Their commit dates record the import. Dates below record package publication in UTC. Each change link compares the application files in two successive releases. The [download page](https://drenlabs.github.io/#downloads) and [release archive](https://github.com/drenlabs/drenlabs.github.io/releases) host the desktop packages.

| Public beta | Published | Changes since the preceding release | Source files |
| --- | --- | --- | ---: |
| [2.68.47](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.47-beta.1) | 2027-01-01 | [View changes](https://github.com/drenlabs/DREN/compare/v2.68.46-beta.1...v2.68.47-beta.1) · Local website requests, Swarm assignments, command receipts and new file checks | 219 |
| [2.68.46](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.46-beta.1) | 2026-12-29 | [View changes](https://github.com/drenlabs/DREN/compare/v2.68.39-beta.1...v2.68.46-beta.1) · Live command output, interruptible waits, automatic local context growth and browser improvements | 218 |
| [2.68.39](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.39-beta.1) | 2026-12-28 | [View changes](https://github.com/drenlabs/DREN/compare/v2.68.38-beta.1...v2.68.39-beta.1) · Chat history handling, subagent selection and tool-call ordering fixes | 213 |
| [2.68.38](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.38-beta.1) | 2026-12-26 | [View changes](https://github.com/drenlabs/DREN/compare/v2.68.33-beta.1...v2.68.38-beta.1) · Worker selection, tool result handling and optional daily activity counts | 213 |
| [2.68.33](https://github.com/drenlabs/drenlabs.github.io/releases/tag/v2.68.33-beta.1) | 2026-12-23 | First public beta in the release archive | 204 |

Counts cover every entry in each source package’s manifest, including assets and documentation. Between 2.68.46 and 2.68.47, one file was added and 12 changed. The remaining 206 files have identical hashes.

## Verify version 2.68.47

Download [DREN-2.68.47-source.zip](https://github.com/drenlabs/drenlabs.github.io/releases/download/v2.68.47-beta.1/DREN-2.68.47-source.zip) and the [published checksums](https://github.com/drenlabs/drenlabs.github.io/releases/download/v2.68.47-beta.1/SHA256SUMS.txt). The source ZIP has this SHA-256 digest.

```text
73029b7a8e58377b05b7f3a3841406ee2c433fda257e3628184f0e9a251ebd1b
```

The release downloads below the version links are hosted by the website repository. The corresponding tags here identify the application source. GitHub’s automatic source attachments on those releases contain the website. Choose the named desktop source ZIP above.

To verify the published version in a separate folder, run `git worktree add --detach ../DREN-2.68.47 v2.68.47-beta.1` in your clone. From that folder, run the following Python code to compare its files with the [release manifest](https://github.com/drenlabs/DREN/blob/v2.68.47-beta.1/RELEASE-MANIFEST.json). The main branch includes changes made after the release.

```python
from hashlib import sha256
import json
from pathlib import Path

files = json.loads(Path("RELEASE-MANIFEST.json").read_text(encoding="utf-8"))["files"]
for name, expected in files.items():
    data = Path(name).read_bytes()
    if len(data) != expected["size"] or sha256(data).hexdigest() != expected["sha256"]:
        raise SystemExit(f"Mismatch in {name}")
print(f"Verified {len(files)} files")
```

To rebuild all four archives, follow [Package changes](CONTRIBUTING.md#package-changes). The reference build used Linux, CPython 3.14.11, and a file creation mask of `022`. Compression libraries and file modes can affect archive bytes.
