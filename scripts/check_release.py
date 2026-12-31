"""Check a locally built source distribution without extracting or executing it."""
import argparse
import json
from pathlib import PurePosixPath
import posixpath
import re
import subprocess
import tarfile
import tomllib


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--tracked", action="store_true",
                        help="Require exactly the files in the current Git index")
    args = parser.parse_args()
    files = {}
    private = re.compile(
        r"(?i)/(?:home|mnt|Users|root)/|\b(?:192\.168|10\.\d+)\.\d+\.\d+\b|"
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:sk-|hf_|ghp_)[A-Za-z0-9_-]{20,}|"
        r"\bBearer [A-Za-z0-9_-]{25,}")
    with tarfile.open(args.archive, "r:gz") as archive:
        for item in archive:
            path = PurePosixPath(item.name)
            check(item.isfile() and len(path.parts) > 1 and path.parts[0] == "Cordite"
                  and ".." not in path.parts and str(path) == item.name,
                  f"Unexpected archive member: {item.name}")
            key = str(path.relative_to("Cordite"))
            check(key not in files and item.size < 4 * 1024 * 1024, f"Duplicate or oversized: {key}")
            check(not ({"local", ".git", "build", "deps", "data", "models", "__pycache__"}
                       & set(path.parts)) and not path.name.startswith("local.")
                  and path.suffix not in {".env", ".key", ".bin", ".log", ".safetensors", ".gguf"},
                  f"Private or generated file: {key}")
            check(item.uid == item.gid == item.mtime == 0 and not (item.uname or item.gname),
                  f"Unnormalized metadata: {key}")
            if path.suffix == ".sh":
                check(item.mode & 0o111, f"Missing executable permission: {key}")
            text = archive.extractfile(item).read().decode("utf-8")
            check(not private.search(text), f"Review potential local or sensitive data: {key}")
            files[key] = text
    for key in ("LICENSE", "THIRD_PARTY.md", "README.md", "CMakeLists.txt", "src/main.cpp",
                "deploy/cordite.service", "scripts/source.sh", "scripts/check_release.py"):
        check(key in files, f"Missing file: {key}")
    config = tomllib.loads(files["example.toml"])["server"]
    check(config["bind"] == "127.0.0.1" and not config["search"] and not config["remote_images"]
          and not config["prefix_cache"], "Review public defaults")
    for key, text in files.items():
        if key.endswith(".py"):
            compile(text, key, "exec")
        if key.endswith(".json"):
            json.loads(text)
    revision = re.search(r'revision\[\] = "([0-9a-f]{40})"', files["src/hub_manifest.hpp"])
    check(revision and f"--revision {revision[1]}" in files["README.md"]
          and all(f"/tree/{revision[1]}" in files[key] for key in ("README.md", "docs/CLI.md")),
          "Check Hub revision in the README and CLI guide")
    links = examples = 0
    for key, text in files.items():
        if not key.endswith(".md"):
            continue
        for match in re.finditer(r"^(~~~|```)(sh|bash|toml|python)\n(.*?)^\1 *$", text, re.M | re.S):
            language, snippet = match[2], match[3]
            location = f"{key} at line {text.count(chr(10), 0, match.start()) + 1}"
            if language == "toml":
                tomllib.loads(snippet)
            elif language == "python":
                compile(snippet, location, "exec")
            else:
                parsed = subprocess.run(["bash", "--noprofile", "--norc", "-n"], input=snippet,
                                        capture_output=True, text=True, env={})
                check(not parsed.returncode, f"Invalid shell syntax in {location}")
                for script in re.findall(r"(?:scripts|tests)/[\w.-]+\.(?:sh|py)\b", snippet):
                    check(script in files, f"Missing {script} in {location}")
            examples += 1
        for url in re.findall(r"\]\(([^)\s]+)\)", text):
            if "://" in url:
                continue
            path, _, fragment = url.partition("#")
            target = posixpath.normpath(posixpath.join(posixpath.dirname(key), path)) if path else key
            check(target in files, f"Broken link in {key}: {url}")
            if fragment:
                headings = re.findall(r"^#+ (.*)$", files[target], flags=re.M)
                slugs = {re.sub(r"[^a-z0-9 -]", "", h.lower().strip()).replace(" ", "-")
                         for h in headings}
                check(fragment in slugs, f"Missing heading in {key}: {url}")
            links += 1
    if args.tracked:
        index = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
        delta = set(files).symmetric_difference(filter(None, index))
        check(not delta, f"Git index and source list differ: {sorted(delta)}")
    print(f"Checked {len(files)} source files, {examples} examples and {links} local documentation links")


if __name__ == "__main__":
    main()
