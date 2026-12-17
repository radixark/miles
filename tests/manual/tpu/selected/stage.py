import concurrent.futures
import json
import os
import pathlib
import re
import subprocess
import sys

P = pathlib.Path


def read(url, a=None, b=None):
    args = [] if a is None else ["-r", f"{a}-{b - 1}", "--max-filesize", str(max(16384, b - a))]
    data = subprocess.check_output(["curl", "--retry", "4", "-fsSL", "--max-time", "240", *args, url])
    if a is not None:
        assert len(data) == b - a, (len(data), b - a)
    return data


def get(repo, layers, prefix=None):
    m = repo.split("/")[-1]
    p = P(os.environ.get("TPU_MODEL_DIR", "/dev/shm/models")) / m
    p.mkdir(parents=True, exist_ok=True)
    rev = cases[m]["rev"]
    if (p / "rev").exists() and (p / "rev").read_text().strip() != rev:
        raise ValueError(f"revision mismatch in {p}, use a fresh TPU_MODEL_DIR")
    api = json.loads(read(f"https://huggingface.co/api/models/{repo}/revision/{rev}"))
    files = [s["rfilename"] for s in api["siblings"]]
    url = f"https://huggingface.co/{repo}/resolve/{rev}/"
    (p / "config.json").write_bytes(read(url + "config.json"))
    if "tokenizer.json" in files:
        (p / "tokenizer.json").write_bytes(read(url + "tokenizer.json"))
    if m == "Kimi-K3":
        (p / "tiktoken.model").write_bytes(read(url + "tiktoken.model"))
    if m == "Qwen4-35B-A3B":
        (p / "tokenizer.json").write_bytes(read(url + "tokenizer-compat/tokenizer.json"))
    if "model.safetensors.index.json" in files:
        idx = json.loads(read(url + "model.safetensors.index.json"))["weight_map"]
    else:
        idx = None

    def wanted(k):
        if k == "lm_head.weight":
            return True
        if prefix:
            return prefix(k)
        z = re.match(r"^model\.(?:language_model\.)?(?:layers\.(\d+)\.|(?:embed_tokens|norm)\.weight$)", k)
        return z and (z[1] is None or not layers or int(z[1]) in layers)

    shards = sorted(set(idx[k] for k in idx if wanted(k))) if idx else ["model.safetensors"]

    def header(shard):
        u = url + shard
        n = int.from_bytes(read(u, 0, 8), "little")
        return u, n + 8, json.loads(read(u, 8, n + 8))

    jobs = []
    meta = {}
    total = 0
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for u, n, h in pool.map(header, shards):
            ranges = []
            for key, t in h.items():
                if not wanted(key):
                    continue
                a, b = t["data_offsets"]
                a += n
                b += n
                ranges.append((a, b, key, t))
            end = -50000
            name = u.split("/")[-1]
            for a, b, key, t in sorted(ranges):
                if a > end + 16384:
                    start = a
                    path = p / (name + "." + str(a))
                    jobs.append([u, path, a, b])
                else:
                    jobs[-1][-1] = b
                end = b
                total += b - a
                meta[key] = [path.name, a - start, t["shape"], t["dtype"]]
    print("PLAN", m, len(meta), len(jobs), total, flush=True)
    todo = []
    for u, path, a, b in jobs:
        if (
            (p / "rev").exists()
            and path.exists()
            and path.stat().st_size == b - a
            and (p / (path.name + ".ok")).exists()
        ):
            continue
        # A failed refill must not leave an old success marker on a preallocated file.
        (p / (path.name + ".ok")).unlink(missing_ok=True)
        with open(path, "wb") as f:
            f.truncate(b - a)
        for x in range(a, b, 64 << 20):
            todo.append((u, path, x, min(x + (64 << 20), b), x - a))

    def transfer(job):
        u, path, a, b, offset = job
        chunk = read(u, a, b)
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(chunk)

    with concurrent.futures.ThreadPoolExecutor(9) as pool:
        for i, _ in enumerate(pool.map(transfer, todo)):
            if i % 40 == 0:
                print("fetch", m, i, len(todo), flush=True)
    for _, path, _, _ in jobs:
        (p / (path.name + ".ok")).touch()
    (p / "tensors.json").write_text(json.dumps(meta))
    (p / "rev").write_text(rev)
    print("READY", m, rev, flush=True)


cases = json.loads(P(__file__).with_name("cases.json").read_text())


def new(key):
    v = cases[key]
    decoder = v["prefix"]
    other = decoder[:-7]

    def wanted(k):
        if decoder == "layers." and k in (
            "embed.weight",
            "hc_head_base",
            "hc_head_fn",
            "hc_head_scale",
            "norm.weight",
            "head.weight",
        ):
            return True
        if k.startswith(decoder):
            i = int(k[len(decoder) :].split(".")[0])
            if i not in v["layers"]:
                return False
            return True
        if k == "language_model.lm_head.weight":
            return True
        return k.startswith(other) and k[len(other) :].startswith(
            ("embed_tokens.", "norm.", "hyper_connection_mixer.", "output_attn_res_")
        )

    get(v["repo"], v["layers"], wanted)


for k in sys.argv[1:]:
    new(k)
