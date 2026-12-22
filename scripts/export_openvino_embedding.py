#!/usr/bin/env python3
"""Write an OpenVINO model directory for the engine's `openvino` executor.

Reshapes an ONNX encoder to one fixed (batch, seq), saves f32 IR, copies the
tokenizer and writes `npu-manifest.toml`.
"""

import argparse
import shutil
from pathlib import Path

import openvino as ov
from openvino import opset13 as ops


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("onnx", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--model-id", default="bge-m3")
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    args = ap.parse_args()

    model = ov.Core().read_model(args.onnx)
    names = [i.get_any_name() for i in model.inputs]
    if sorted(names) != ["attention_mask", "input_ids"]:
        raise SystemExit(f"expected input_ids and attention_mask, got {names}")
    model.reshape({n: [args.batch, args.seq] for n in names})
    states = model.get_results()[0].input_value(0)
    shape = states.get_partial_shape()
    if shape.rank.get_length() != 3:
        raise SystemExit(f"first output must be [batch, seq, hidden], got {shape}")
    hidden = shape[2].get_length()
    if args.pooling == "cls":
        # CLS pooling lives in the graph; mean pooling is done by the engine.
        cls = ops.gather(states, ops.constant(0, ov.Type.i64), ops.constant(1, ov.Type.i64))
        model = ov.Model([cls], model.get_parameters(), "cls_pooled")
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"b{args.batch}s{args.seq}.xml"
    ov.save_model(model, args.out / name, compress_to_fp16=False)
    shutil.copyfile(args.tokenizer, args.out / "tokenizer.json")
    (args.out / "npu-manifest.toml").write_text(
        f'model_id = "{args.model_id}"\n'
        f'tokenizer_path = "tokenizer.json"\n'
        f'pooling = "{"graph" if args.pooling == "cls" else "mean"}"\n'
        f'executor = "openvino"\n'
        f'numerics = "openvino-f32"\n'
        f"hidden_dim = {hidden}\n"
        f"max_seq_len = {args.seq}\n\n"
        f"[[graphs]]\n"
        f"batch = {args.batch}\n"
        f"seq = {args.seq}\n"
        f'dtype = "f32"\n'
        f'file_name = "{name}"\n'
    )


if __name__ == "__main__":
    main()
