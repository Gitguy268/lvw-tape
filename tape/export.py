"""Export a checkpoint to every format and check each against PyTorch on real test audio.

python -m tape.export --ckpt runs/gru32/best.pt --out exports/gru32
Writes (all local): model.safetensors, lvw-tape.onnx (+ fp16, int8), openvino/ (fp32, fp16),
mlx/ (weights + runner), lvw-tape-f32.gguf / -f16.gguf, lvw-tape.json (+ JS check), checks.json.
"""
import argparse, json, shutil, subprocess
from pathlib import Path

import numpy as np
import torch

from .model import CONFIG_NAMES, LA, TapeGRU, features

REF_SECONDS = 1.0


def np_gru(w, x, c):
    """Reference GRU in NumPy from a flat weight dict (used for the GGUF check)."""
    H = w["out.weight"].shape[1]
    wih, whh, bih, bhh = w["rnn.weight_ih_l0"], w["rnn.weight_hh_l0"], w["rnn.bias_ih_l0"], w["rnn.bias_hh_l0"]
    bi = bih + wih[:, 2 + c]
    wd, wx = wih[:, 0], wih[:, 1]
    xd = np.concatenate([np.zeros(LA, np.float32), x])
    h = np.zeros(H, np.float32)
    y = np.empty_like(x)
    sig = lambda v: 1 / (1 + np.exp(-v))
    for t, xt in enumerate(x):
        gi, gh = wd * xd[t] + wx * xt + bi, whh @ h + bhh
        r, z = sig(gi[:H] + gh[:H]), sig(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h = (1 - z) * n + z * h
        y[t] = xd[t] + w["out.weight"][0] @ h + w["out.bias"][0]
    return y


def diff(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return {"max_abs_diff": float(np.abs(a - b).max()), "esr_vs_torch": float(((a - b) ** 2).sum() / (b ** 2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prep", default="data/prep")
    ap.add_argument("--fits", default=None, help="fits.json from eval (wow/flutter, hiss)")
    a = ap.parse_args()
    out = Path(a.out); (out / "ref").mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.ckpt, weights_only=False)
    model = TapeGRU(ck["hidden"]); model.load_state_dict(ck["model"]); model.eval()
    H = ck["hidden"]
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    checks = {"checkpoint": a.ckpt, "hidden": H, "params": int(sum(v.size for v in sd.values())), "formats": {}}

    # Reference: 1 s of real test audio per config, continuous run from a zero state.
    refs = {}
    for c, name in enumerate(CONFIG_NAMES):
        p = Path(a.prep) / name / "test" / "x.npy"
        x = np.asarray(np.load(p, mmap_mode="r")[48000 * 60:48000 * 60 + int(48000 * REF_SECONDS)], np.float32)
        with torch.no_grad():
            y = model(features(torch.from_numpy(x)[None], torch.tensor([c])))[0][0, :, 0].numpy()
        refs[name] = (x, y)
        x.tofile(out / "ref" / f"{name}.in.f32"); y.tofile(out / "ref" / f"{name}.out.f32")

    # PyTorch weights as safetensors
    from safetensors.numpy import save_file
    save_file(sd, out / "model.safetensors", metadata={"hidden": str(H), "configs": ",".join(CONFIG_NAMES)})
    torch.save({"model": model.state_dict(), "hidden": H, "configs": CONFIG_NAMES}, out / "model.pt")

    # ONNX fp32: feats (1, T, 2+n) and h0 (1, 1, H) -> y, hn, so the app can stream blocks.
    import onnxruntime as ort
    onnx32 = out / "lvw-tape.onnx"
    dummy = (features(torch.zeros(1, 256), torch.tensor([0])), torch.zeros(1, 1, H))
    torch.onnx.export(model, dummy, onnx32, input_names=["feats", "h0"], output_names=["y", "hn"],
                      dynamic_axes={"feats": {1: "T"}, "y": {1: "T"}}, opset_version=17, dynamo=False)

    def run_onnx(path):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        res = {}
        for c, name in enumerate(CONFIG_NAMES):
            x, y = refs[name]
            f = features(torch.from_numpy(x)[None], torch.tensor([c])).numpy()
            res[name] = diff(s.run(None, {"feats": f, "h0": np.zeros((1, 1, H), np.float32)})[0], y)
        return res

    checks["formats"]["onnx_fp32"] = run_onnx(onnx32)
    import onnx
    from onnxruntime.transformers import float16
    m16 = float16.convert_float_to_float16(onnx.load(onnx32), keep_io_types=True)
    onnx.save(m16, out / "lvw-tape-fp16.onnx")
    try:
        checks["formats"]["onnx_fp16"] = run_onnx(out / "lvw-tape-fp16.onnx")
    except Exception as e:  # ORT's CPU GRU kernel may be fp32-only
        m16 = float16.convert_float_to_float16(onnx.load(onnx32), keep_io_types=True, op_block_list=["GRU"])
        onnx.save(m16, out / "lvw-tape-fp16.onnx")
        checks["formats"]["onnx_fp16"] = {"note": f"GRU kept fp32 (ORT CPU: {type(e).__name__})", **run_onnx(out / "lvw-tape-fp16.onnx")}
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(onnx32, out / "lvw-tape-int8.onnx", weight_type=QuantType.QInt8)
    q = onnx.load(out / "lvw-tape-int8.onnx")
    checks["formats"]["onnx_int8"] = {"quantized_ops": sorted({n.op_type for n in q.graph.node if "Integer" in n.op_type or "Quant" in n.op_type}),
                                      **run_onnx(out / "lvw-tape-int8.onnx")}

    # OpenVINO IR from the ONNX graph
    import openvino as ov
    core = ov.Core()
    for tag, fp16 in (("fp32", False), ("fp16", True)):
        d = out / "openvino" / tag; d.mkdir(parents=True, exist_ok=True)
        ov.save_model(ov.convert_model(onnx32), d / "lvw-tape.xml", compress_to_fp16=fp16)
        cm = core.compile_model(d / "lvw-tape.xml", "CPU")
        res = {}
        for c, name in enumerate(CONFIG_NAMES):
            x, y = refs[name]
            f = features(torch.from_numpy(x)[None], torch.tensor([c])).numpy()
            r = cm({"feats": f, "h0": np.zeros((1, 1, H), np.float32)})
            res[name] = diff(r[cm.output("y")], y)
        checks["formats"][f"openvino_{tag}"] = res

    # MLX: weights + a small runner (mlx.nn has no drop-in that matches torch's GRU bias layout)
    md = out / "mlx"; md.mkdir(exist_ok=True)
    import mlx.core as mx
    mx.save_safetensors(str(md / "weights.safetensors"), {k: mx.array(v) for k, v in sd.items()})
    (md / "config.json").write_text(json.dumps({"hidden": H, "configs": CONFIG_NAMES, "sample_rate": 48000, "lookahead": LA}))
    shutil.copy(Path(__file__).parent / "mlx_run.py", md / "mlx_run.py")
    from .mlx_run import load as mlx_load, run as mlx_run
    mw = mlx_load(md)
    checks["formats"]["mlx_fp32"] = {n: diff(mlx_run(mw, refs[n][0][:4800], c), refs[n][1][:4800])
                                     for c, n in enumerate(CONFIG_NAMES)}

    # GGUF: a tensor container (no llama.cpp runtime runs a GRU); checked by reading it back
    import gguf
    for tag, dt in (("f32", np.float32), ("f16", np.float16)):
        path = out / f"lvw-tape-{tag}.gguf"
        wr = gguf.GGUFWriter(str(path), "lvw_tape_gru")
        wr.add_uint32("lvw_tape_gru.hidden", H)
        wr.add_string("lvw_tape_gru.configs", ",".join(CONFIG_NAMES))
        wr.add_uint32("lvw_tape_gru.sample_rate", 48000)
        wr.add_uint32("lvw_tape_gru.lookahead", LA)
        for k, v in sd.items():
            wr.add_tensor(k, v.astype(dt) if v.ndim > 1 else v)
        wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()
        rd = gguf.GGUFReader(str(path))
        w = {t.name: np.asarray(t.data, np.float32).reshape(sd[t.name].shape) for t in rd.tensors}
        checks["formats"][f"gguf_{tag}"] = {n: diff(np_gru(w, refs[n][0][:4800], c), refs[n][1][:4800])
                                            for c, n in enumerate(CONFIG_NAMES)}

    # JSON for the AudioWorklet runtime (js/tape-gru.js), with the wow/flutter and hiss fits
    j = {"format": "lvw-tape/1", "sample_rate": 48000, "configs": CONFIG_NAMES,
         "gru": {"hidden": H, "lookahead": LA, "weight_ih": sd["rnn.weight_ih_l0"].ravel().tolist(),
                 "weight_hh": sd["rnn.weight_hh_l0"].ravel().tolist(), "bias_ih": sd["rnn.bias_ih_l0"].tolist(),
                 "bias_hh": sd["rnn.bias_hh_l0"].tolist(), "out_weight": sd["out.weight"].ravel().tolist(),
                 "out_bias": sd["out.bias"].tolist()}}
    if a.fits and Path(a.fits).exists():
        from . import wf
        fits = json.loads(Path(a.fits).read_text())
        j["tapes"] = {n: {"wow_flutter_delay_s_at_100hz": wf.delay_table(wf.synth(f["wow_flutter"])).astype(np.float32).tolist(),
                          "hiss_fir": f["hiss"]["fir"]} for n, f in fits.items() if "wow_flutter" in f and "hiss" in f}
    (out / "lvw-tape.json").write_text(json.dumps(j))
    js = Path(__file__).parent.parent / "js"
    shutil.copy(js / "tape-gru.js", out / "tape-gru.js")
    r = subprocess.run(["node", str(js / "check.mjs"), str(out)], capture_output=True, text=True, check=True)
    checks["formats"]["js_worklet_runtime"] = json.loads(r.stdout)

    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    for k, v in checks["formats"].items():
        worst = max((d.get("max_abs_diff", 0) for d in (v.get("configs", v)).values() if isinstance(d, dict)), default=None)
        print(f"{k:20s} worst max|diff| {worst}")
    print("realtime:", json.dumps(checks["formats"]["js_worklet_runtime"]["realtime"]))


if __name__ == "__main__":
    main()
