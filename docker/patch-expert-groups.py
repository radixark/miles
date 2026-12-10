from pathlib import Path

path = Path("/opt/sglang/lib/python3.12/site-packages/megatron/bridge/peft/multi_lora_layers.py")
source = path.read_text()
old = "            x_sorted = torch._grouped_mm(x_sorted, weights.transpose(-2, -1), offsets)"
new = """            if weights.shape[0] < 1024:
                x_sorted = torch._grouped_mm(x_sorted, weights.transpose(-2, -1), offsets)
            else:
                outputs, row_start = [], 0
                for start in range(0, weights.shape[0], 1023):
                    end = min(start + 1023, weights.shape[0])
                    row_end = int(offsets[end - 1].item())
                    outputs.append(torch._grouped_mm(
                        x_sorted[row_start:row_end],
                        weights[start:end].transpose(-2, -1),
                        offsets[start:end] - row_start,
                    ))
                    row_start = row_end
                x_sorted = torch.cat(outputs, dim=0)"""
assert source.count(old) == 1
updated = source.replace(old, new)
compile(updated, str(path), "exec")
path.write_text(updated)
print("Applied bounded grouped GEMM", flush=True)
