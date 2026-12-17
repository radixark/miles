import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch_tpu  # noqa: F401
from tokenizers import Tokenizer
from torchtitan.distributed.spmd_types import _spmd_mesh_stack

from miles.backends.torchtitan_utils import compat
from miles.backends.torchtitan_utils import config as c  # noqa: F401
from miles.kernels.tpu.moe import grouped_experts

if int(os.getenv("WORLD_SIZE", "1")) != 1:
    raise ValueError("selected-layer checks require one rank")
for key in ("RANK", "LOCAL_RANK"):
    os.environ.setdefault(key, "0")
for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
if "MASTER_PORT" not in os.environ:
    first_device = os.environ.get("TORCH_TPU_JOB_DEVICE_IDS", "0").split(",")[0]
    os.environ["MASTER_PORT"] = str(16317 + int(first_device))
_spmd_mesh_stack()
compat.install()
torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.automatic_dynamic_shapes = False
torch.autograd.set_multithreading_enabled(False)
torch.manual_seed(42)
torch.set_num_threads(24)
name = sys.argv[1]
case = json.loads(Path(__file__).with_name("cases.json").read_text())[name]
layer_ids = case["layers"]
path = Path(os.environ.get("TPU_MODEL_DIR", "/dev/shm/models")) / name
layout = json.loads((path / "tensors.json").read_text())
layer_prefix = case["prefix"]
staged = {int(k[len(layer_prefix) :].split(".", 1)[0]) for k in layout if k.startswith(layer_prefix)}
if (path / "rev").read_text().strip() != case["rev"] or sorted(staged) != layer_ids:
    raise ValueError(f"Staged weights for {name} do not match cases.json. Run stage.py again in a fresh TPU_MODEL_DIR")
conf = json.loads((path / "config.json").read_text())
cfg = conf.get("text_config", conf)
maps = {}


def titan_key(key):
    """TorchTitan numbers the selected decoder layers consecutively, starting at zero."""
    if not key.startswith(layer_prefix):
        return key
    source, suffix = key[len(layer_prefix) :].split(".", 1)
    return f"{layer_prefix}{layer_ids.index(int(source))}.{suffix}"


def raw(k):
    f, o, shape, d = layout[k]
    if f not in maps:
        maps[f] = torch.from_file(str(path / f), shared=False, size=(path / f).stat().st_size, dtype=torch.uint8)
    dt = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F8_E4M3": torch.float8_e4m3fn,
        "F8_E8M0": torch.float8_e8m0fnu,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I64": torch.int64,
    }[d]
    return maps[f][o : o + math.prod(shape) * dt.itemsize].view(dt).view(shape)


def weight(k):
    w = raw(k)
    if w.dtype == torch.float8_e4m3fn:
        scale = raw(k + "_scale_inv" if k + "_scale_inv" in layout else k[:-6] + "scale").float()
        a, b = w.shape
        rows, cols = conf["quantization_config"]["weight_block_size"]
        scale = scale.repeat_interleave(rows, 0).repeat_interleave(cols, 1)
        return (w.float() * scale[:a, :b]).bfloat16()
    return w


def data(n, lengths=None):
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    texts = [
        "A red kite flew over the river on a sunny day. ",
        "Two plus three equals five. Four plus five equals nine. ",
    ]
    ids = []
    pos = []
    targets = []
    if lengths is None:
        lengths = [n // 2 - 3, n // 2 + 3]
    else:
        texts.append("The capital of France is Paris. The capital of Japan is Tokyo. ")
    for txt, length in zip(texts, lengths, strict=True):
        z = tok.encode(txt * 120, add_special_tokens=False).ids[:length]
        assert len(z) == length
        ids += z
        pos += list(range(length))
        targets += z[1:] + [-100]
    return tuple(torch.tensor(x, dtype=d) for x, d in [(ids, torch.int32), (pos, torch.int32), (targets, torch.long)])


def train(stages, x, gold, pos=None, *, fused_head=False):
    from engine import build

    if pos is None:
        pos = torch.arange(x.numel(), dtype=torch.int32)
    data = {"tokens": x.cpu(), "position_ids": pos.cpu().flatten().int(), "gold": gold}

    n = gold.numel()
    pad = n - x.numel()
    tokens = torch.nn.functional.pad(data["tokens"], (0, pad))
    positions = torch.cat((data["position_ids"], torch.arange(pad, dtype=torch.int32)))

    def ce(output, batch):
        if fused_head:
            assert data is batch
            loss = model.compute_loss(output.squeeze(0))
        else:
            loss = F.cross_entropy(output.reshape(n, -1).float(), batch["gold"])
        return loss, {"ce": loss.detach()}

    t = build(stages, path, tokens, positions, 2, torch.bfloat16 if fused_head else None, fused_head)
    model = t.model_parts[0]
    params = dict(model.named_parameters())
    losses, norms, history = [], [], []
    try:
        for step in range(2):
            t.zero_grad()
            loss = t.run_forward_backward([data], ce)[0]["ce"].item()
            losses.append(loss)
            print("LOSS", step, loss, time.time())
            if fused_head:
                for key, p in params.items():
                    digest = hashlib.sha256(p.grad.contiguous().view(torch.uint8).numpy()).hexdigest()
                    print("HASH", step, key, digest)
            probes = {}
            probed = set()
            for i, stage in enumerate(model.stages):
                for key in stage.weights:
                    # A tied embedding cannot also witness the output stage's gradient.
                    if key in probed:
                        continue
                    param = params[key]
                    if param.grad is None:
                        continue
                    for start, chunk in enumerate(param.grad.view(-1).split(1 << 23)):
                        j = chunk.abs().argmax().item()
                        if chunk[j] != 0:
                            index = (start << 23) + j
                            probed.add(key)
                            probes[i] = (key, index, param.detach().view(-1)[index].item(), chunk[j].item())
                            break
                    if i in probes:
                        break
                assert i in probes, (i, list(stage.weights))
            if fused_head:
                for i in range(len(layer_ids)):
                    prefix = f"layers.{i}.attention."
                    key = prefix + "in_proj_q.weight"
                    if key not in params:
                        key = prefix + "wq.weight"
                    probe = params[key].grad.norm().item()
                    assert math.isfinite(probe) and probe > 0
                    print("QUERY", step, key, probe)
            g = t.apply_optimizer_step().grad_norm
            print("STEP", step, g, time.time())
            assert math.isfinite(g) and g > 0 and t.step == step + 1
            norms.append(g)
            checks = []
            for i, (key, index, before, grad) in probes.items():
                delta = params[key].detach().view(-1)[index].item() - before
                assert math.isfinite(delta) and delta != 0, (i, key, grad, delta)
                checks.append([i, key, index, grad, delta])
            history.append(checks)
        t.zero_grad()
        with torch.no_grad():
            last = t.run_forward([data], lambda output, b: ce(output, b)[0])[0].item()
        losses.append(last)
        print("LOSSES", losses)
        assert all(math.isfinite(v) for v in losses) and last < losses[0]
        print(
            "PASS",
            json.dumps(
                dict(
                    model=name,
                    inputs=hashlib.sha256(data["tokens"].numpy().tobytes()).hexdigest(),
                    optimizer=type(t.optimizers.optimizers[0]).__name__,
                    params=sum(p.numel() for p in params.values()),
                    tokens=x.numel(),
                    revision=(path / "rev").read_text(),
                    loss=losses,
                    grad_norm=norms,
                    check=history,
                )
            ),
        )
    finally:
        torch.distributed.destroy_process_group()


F = torch.nn.functional
nn = torch.nn


def grouped(x, ids, probs, wu, wd, act, limit=None):
    def activation(gate, up):
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        return act(gate) * up

    return grouped_experts(x, ids, probs, wu, wd, activation=activation)


def load(layer, prefix):
    sd = {k[len(prefix) :]: weight(k) for k in layout if k.startswith(prefix)}
    layer.load_state_dict(sd, assign=True, strict=True)
    return layer


lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6])


def unpack(w, s):
    if s.dtype == torch.uint8:
        s = s.view(torch.float8_e8m0fnu)
    a = w.view(torch.uint8)
    bits = torch.stack((a & 15, a >> 4), -1).view(*s.shape, -1)
    return (lut[bits.int()] * s.float().unsqueeze(-1)).flatten(-2).bfloat16()


def single(n):
    t = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokens = t.encode(
        "The garden gate is blue. Every day the blue bird sings near the green tree. " * 200,
        add_special_tokens=False,
    ).ids[: n + 1]
    assert len(tokens) == n + 1
    return torch.tensor(tokens[:-1], dtype=torch.int32), torch.tensor(tokens[1:], dtype=torch.long)
