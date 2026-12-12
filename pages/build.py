"""Assemble the static site and verify the pinned browser model weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

from fold_decoder import optimize_decoder
from speaker import restore_speaker, SOURCE as SPEAKER_SOURCE

ROOT = Path(__file__).resolve().parent.parent
MODEL_REVISION = "19b94afe41de738624b2f3afc75b4cd56221fbeb"
MODEL_URL = f"https://huggingface.co/Masterx/chatterbox-multilingual-v3-ONNX/resolve/{MODEL_REVISION}/"
MODELS = {
    "conditional_decoder": (
        "conditional_decoder", "f494d8fed14f269e969a58ccbd627cdfb5eb889d0816c7fde09621fdcb160128",
        "f41f149c1a30c273133739e873294e28dbc3c4ae6376b0a501e9cd21de286835", True,
    ),
    "embed_tokens": (
        "embed_tokens", "c8dd692ee8dfc9099baf39c8074e9bcc0a760e8c25ae1cac4a8c62c7cf4536bc",
        "d263116bec8ae582953c99bdffa9ecd53914d1ae2732da8455e361ed5baa2a9a", False,
    ),
    "language_model": (
        "language_model_q4", "91846c24706116f87b39aac5b13aa1a67243b6f973bc433327d143b8eff9fde6",
        "621a963492f871ccc841592c6ca117bf88dbea4c0c25d61be4391197c8b878b0", False,
    ),
    "speech_encoder": (
        "speech_encoder", "012a9583c0a9560afa11307b585f1e799fca0e1701bdae53fa34766da78f8eae",
        "f1f663a1a03aa885f8f0fcaa730dd8dfbce8caad514093b13c9682a4a2842990", True,
    ),
}
PART_BYTES = 32 * 1024 * 1024


def get_model_file(relative, model_source):
    if model_source:
        return (model_source / relative).open("rb")
    return urlopen(MODEL_URL + relative, timeout=90)


def stage_model_file(filename, expected_sha, folder, model_source):
    digest = hashlib.sha256()
    recorded = folder / filename
    with get_model_file(f"onnx/{filename}", model_source) as original, recorded.open("wb") as output:
        while data := original.read(PART_BYTES):
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != expected_sha:
        raise ValueError(f"Unexpected SHA-256 for {filename}")
    return recorded


def build_model(name, spec, destination, model_source):
    source, graph_sha, data_sha, quantize = spec
    size = 0
    parts = []
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        source_graph = stage_model_file(f"{source}.onnx", graph_sha, folder, model_source)
        stage_model_file(f"{source}.onnx_data", data_sha, folder, model_source)
        graph = onnx.load(source_graph)
        combined = folder / "browser.onnx"
        if quantize:
            quantizer = MatMulNBitsQuantizer(graph, block_size=32, is_symmetric=True)
            quantizer.process()
            quantizer.model.save_model_to_file(str(combined), use_external_data_format=False)
            del quantizer
        else:
            onnx.save_model(graph, combined, save_as_external_data=False)
        del graph
        if name == "speech_encoder":
            # Restore the unquantized V3 speaker projection after Q4 packaging.
            encoder = onnx.load(combined)
            restore_speaker(encoder)
            onnx.save_model(encoder, combined)
        elif name == "conditional_decoder":
            optimize_decoder(combined)
        with combined.open("rb") as model:
            while data := model.read(PART_BYTES):
                prefix = "guided-decoder" if name == "conditional_decoder" else name
                part = f"{prefix}-{len(parts):02d}.bin"
                (destination / part).write_bytes(data)
                size += len(data)
                parts.append(part)
    print(f"Verified and packed {name}: {size:,} bytes", flush=True)
    return {"size": size, "parts": parts}


def build(output, node_modules, model_source):
    model_dir = f"models-{MODEL_REVISION[:12]}-q4-speaker-v2"
    models = output / model_dir
    vendor = output / "vendor"
    models.mkdir(parents=True, exist_ok=True)
    vendor.mkdir(exist_ok=True)
    engine = (ROOT / "pages/engine.js").read_text(encoding="utf-8")
    inference = (ROOT / "pages/inference.js").read_text(encoding="utf-8")
    quality = (ROOT / "pages/quality.js").read_text(encoding="utf-8")
    version = hashlib.sha256((engine + inference + quality + model_dir).encode("utf-8")).hexdigest()[:12]
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    html = html.replace('<html lang="ko">', '<html lang="ko" data-engine="browser">', 1)
    html = html.replace("import('./engine.js')", f"import('./engine-{version}.js')", 1)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / f"engine-{version}.js").write_text(engine.replace("./inference.js", f"./inference-{version}.js", 1), encoding="utf-8")
    inference = inference.replace("./quality.js", f"./quality-{version}.js", 1).replace("./models/", f"./{model_dir}/", 1)
    (output / f"inference-{version}.js").write_text(inference, encoding="utf-8")
    (output / f"quality-{version}.js").write_text(quality, encoding="utf-8")
    shutil.copyfile(ROOT / "recorder-worklet.js", output / "recorder-worklet.js")
    shutil.copyfile(ROOT / "pages/isolate.js", output / "isolate.js")

    browser_files = {
        "onnxruntime-web": ["dist/ort.wasm.min.mjs", "dist/ort-wasm-simd-threaded.mjs", "dist/ort-wasm-simd-threaded.wasm"],
        "@huggingface/tokenizers": ["dist/tokenizers.min.mjs"],
        "@breezystack/lamejs": ["dist/lamejs.js"],
        "soundtouchjs": ["dist/soundtouch.js"],
        "@shiguredo/rnnoise-wasm": ["dist/rnnoise.js"],
    }
    for package, files in browser_files.items():
        for relative in files:
            asset = node_modules / package / relative
            name = asset.with_suffix(".js").name if asset.suffix == ".mjs" else asset.name
            shutil.copyfile(asset, vendor / name)
        if package != "onnxruntime-web":
            license_file = next((node_modules / package).glob("LICENSE*"))
            shutil.copyfile(license_file, vendor / f"{package.split('/')[-1]}-LICENSE.txt")

    licenses = {
        "rnnoise": "https://raw.githubusercontent.com/xiph/rnnoise/70f1d256acd4b34a572f999a05c87bf00b67730d/COPYING",
        "onnxruntime-web": "https://raw.githubusercontent.com/microsoft/onnxruntime/6af1a932e2286d5c58166085d24c68783033edee/LICENSE",
        "chatterbox": "https://raw.githubusercontent.com/resemble-ai/chatterbox/master/LICENSE",
    }
    for name, url in licenses.items():
        with urlopen(url, timeout=30) as response:
            (vendor / f"{name}-LICENSE.txt").write_bytes(response.read())

    (vendor / "sources.txt").write_text(
        "ONNX Runtime Web: https://www.npmjs.com/package/onnxruntime-web/v/1.31.1\n"
        "Tokenizers: https://www.npmjs.com/package/@huggingface/tokenizers/v/0.2.0\n"
        "LAME.js: https://www.npmjs.com/package/@breezystack/lamejs/v/1.2.7\n"
        "SoundTouchJS: https://www.npmjs.com/package/soundtouchjs/v/0.3.0\n"
        "RNNoise: https://www.npmjs.com/package/@shiguredo/rnnoise-wasm/v/2025.1.5\n"
        "Chatterbox model (MIT): " + MODEL_URL.split("/resolve/")[0] + "\n"
        "V3 speaker weights (MIT): " + SPEAKER_SOURCE + "\n",
        encoding="utf-8",
    )
    with get_model_file("tokenizer.json", model_source) as response:
        (models / "tokenizer.json").write_bytes(response.read())

    with ThreadPoolExecutor(max_workers=4) as executor:
        builds = {
            name: executor.submit(build_model, name, spec, models, model_source)
            for name, spec in MODELS.items()
        }
        manifest = {name: future.result() for name, future in builds.items()}
    (models / "manifest-guided.json").write_text(json.dumps(manifest), encoding="utf-8")
    site_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if site_bytes >= 1_000_000_000:
        raise ValueError(f"Site exceeds the GitHub Pages limit: {site_bytes:,} bytes")
    print(f"GitHub Pages site: {site_bytes:,} bytes")


if __name__ == "__main__":
    logging.getLogger("onnxruntime.quantization.matmul_nbits_quantizer").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("node_modules", type=Path)
    parser.add_argument("--model-source", type=Path)
    args = parser.parse_args()
    build(args.output, args.node_modules, args.model_source)
