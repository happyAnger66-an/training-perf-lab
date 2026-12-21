"""Verify the 02.12–02.310 data manifests, including archived diagnostic attempts."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A manifest corresponds to a sampling directory, not necessarily a valid timing round.
EXTRA = {16: 2, 30: 2, 69: 1}


def check(manifest):
    names = set()
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        sample = manifest.parent / name
        relative = Path(name)
        if (relative.is_absolute() or ".." in relative.parts or str(relative) != name
                or name in names or relative.name == "SHA256SUMS"):
            raise ValueError(f"Invalid entry in {manifest}: {name}")
        if not sample.is_file() or sample.resolve() != manifest.parent.resolve() / relative:
            raise ValueError(f"Missing or linked sample: {sample}")
        if hashlib.sha256(sample.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {sample}")
        names.add(name)
    if not names:
        raise ValueError(f"Empty manifest: {manifest}")
    return len(names)


def verify():
    lessons = manifests = samples = 0
    for n in range(12, 311):
        path, = (ROOT / "experiments").glob(f"02.{n}-*")
        files = sorted(path.rglob("SHA256SUMS"))
        if len(files) != 2 + EXTRA.get(n, 0):
            raise ValueError(f"Unexpected number of manifests: {path}")
        lessons += 1
        manifests += len(files)
        samples += sum(check(file) for file in files)
    return lessons, manifests, samples


if __name__ == "__main__":
    lessons, manifests, samples = verify()
    print(f"{lessons} lessons, {manifests} manifests, {samples} verified files")
