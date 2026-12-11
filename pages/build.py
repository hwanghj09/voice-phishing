"""Assemble the static site and verify the pinned browser model weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
MODEL_URL = (
    "https://huggingface.co/ipsilondev/chatterbox-multilingual-ONNX-q4/resolve/"
    "aa4a29a4535badd08b38d55e17112a2bce9a84f0/"
)
MODELS = {
    "conditional_decoder": "0a7fae0f1c2a94f02e4a30e15242b9119be7b4b0428306e0dd9038e05328b85e",
    "embed_tokens": "b213e0cf547c2de64146de96781ae8742a130fe54e1f577bc7e5ec6cfb39be06",
    "language_model": "d4f8bde071758d8e869a5b78e16d78d17c55ec594d445781f29e1ebcf39f1865",
    "speech_encoder": "7d32d3d75572c76cb7cd9e0489932fc758e242780c85ecd16bf6a3c2f0744838",
}
PART_BYTES = 32 * 1024 * 1024


def get_model_file(relative, model_source):
    if model_source:
        return (model_source / relative).open("rb")
    return urlopen(MODEL_URL + relative, timeout=90)


def build_model(name, expected_sha, destination, model_source):
    digest = hashlib.sha256()
    size = 0
    parts = []
    with get_model_file(f"onnx/{name}.onnx", model_source) as model:
        while data := model.read(PART_BYTES):
            part = f"{name}-{len(parts):02d}.bin"
            (destination / part).write_bytes(data)
            digest.update(data)
            size += len(data)
            parts.append(part)
    if digest.hexdigest() != expected_sha:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    print(f"Verified {name}: {size:,} bytes", flush=True)
    return {"size": size, "parts": parts}


def build(output, node_modules, model_source):
    models = output / "models"
    vendor = output / "vendor"
    models.mkdir(parents=True, exist_ok=True)
    vendor.mkdir(exist_ok=True)
    engine = (ROOT / "pages/engine.js").read_text(encoding="utf-8")
    inference = (ROOT / "pages/inference.js").read_bytes()
    version = hashlib.sha256(engine.encode("utf-8") + inference).hexdigest()[:12]
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    html = html.replace('<html lang="ko">', '<html lang="ko" data-engine="browser">', 1)
    html = html.replace("import('./engine.js')", f"import('./engine-{version}.js')", 1)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / f"engine-{version}.js").write_text(engine.replace("./inference.js", f"./inference-{version}.js", 1), encoding="utf-8")
    (output / f"inference-{version}.js").write_bytes(inference)
    shutil.copyfile(ROOT / "recorder-worklet.js", output / "recorder-worklet.js")

    browser_files = {
        "onnxruntime-web": ["dist/ort.wasm.min.mjs", "dist/ort-wasm-simd-threaded.mjs", "dist/ort-wasm-simd-threaded.wasm"],
        "@huggingface/tokenizers": ["dist/tokenizers.min.mjs"],
        "@breezystack/lamejs": ["dist/lamejs.js"],
        "soundtouchjs": ["dist/soundtouch.js"],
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
        "Chatterbox model (MIT): " + MODEL_URL.split("/resolve/")[0] + "\n",
        encoding="utf-8",
    )
    for name in ("tokenizer.json", "tokenizer_config.json"):
        with get_model_file(name, model_source) as response:
            (models / name).write_bytes(response.read())

    with ThreadPoolExecutor(max_workers=4) as executor:
        builds = {
            name: executor.submit(build_model, name, sha, models, model_source)
            for name, sha in MODELS.items()
        }
        manifest = {name: future.result() for name, future in builds.items()}
    (models / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    site_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if site_bytes >= 1_000_000_000:
        raise ValueError(f"Site exceeds the GitHub Pages limit: {site_bytes:,} bytes")
    print(f"GitHub Pages site: {site_bytes:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("node_modules", type=Path)
    parser.add_argument("--model-source", type=Path)
    args = parser.parse_args()
    build(args.output, args.node_modules, args.model_source)
