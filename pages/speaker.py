"""Restore the V3 speaker token missing from the browser T3 prompt."""

import hashlib
from urllib.request import Request, urlopen

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from safetensors.numpy import load


REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
SOURCE = f"https://huggingface.co/ResembleAI/chatterbox/resolve/{REVISION}/"


def _weights(filename, expected_hash, byte_range=None):
    headers = {"Range": f"bytes={byte_range}"} if byte_range else {}
    with urlopen(Request(SOURCE + filename, headers=headers), timeout=90) as response:
        if byte_range and response.status != 206:
            raise ValueError("Missing partial response for T3 projection")
        data = response.read(6_000_000)
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected speaker weights for {filename}")
    return data


def _mel_filters():
    """Slaney-normalized 40-band filters for the 16 kHz voice encoder."""
    mel = np.linspace(0, 15 + np.log(8) * 27 / np.log(6.4), 42)
    edges = np.where(mel < 15, mel * 200 / 3, 1000 * 6.4 ** ((mel - 15) / 27))
    bins = np.arange(201)[:, None] * 40
    left = (bins - edges[:-2]) / np.diff(edges)[:-1]
    right = (edges[2:] - bins) / np.diff(edges)[1:]
    return (np.maximum(0, np.minimum(left, right)) * 2 / (edges[2:] - edges[:-2])).astype(np.float32)


def _speaker_nodes(graph, samples, weights, projection):
    nodes = []

    def op(kind, name, *args, **attributes):
        inputs = []
        for i, arg in enumerate(args):
            if isinstance(arg, str):
                inputs.append(arg)
            else:
                key = f"ve_{name}_{i}"
                # ONNX shape and axis inputs require int64, even on Windows with NumPy 1.x.
                value = np.asarray(arg, dtype=np.int64 if isinstance(arg, (int, list)) else None)
                graph.initializer.append(numpy_helper.from_array(value, key))
                inputs.append(key)
        out = f"ve_{name}"
        nodes.append(helper.make_node(kind, inputs, [out], name=out, **attributes))
        return out

    # Match the native encoder's centered power spectrogram and 10 ms hop.
    padded = op("Pad", "wave", samples, [0, 200, 0, 200], mode="reflect")
    signal = op("Unsqueeze", "channel", padded, [2])
    window = np.hanning(401)[:-1].astype(np.float32)
    spectrum = op("STFT", "spectrum", signal, 160, window, 400)
    squared = op("Mul", "squared", spectrum, spectrum)
    power = op("ReduceSum", "power", squared, [3], keepdims=0)
    mel = op("MatMul", "mel", power, _mel_filters())
    frames = op("Squeeze", "frames", mel, [0])

    # 160 frames per partial utterance, 1.3 windows/s. Include the final
    # partial if at least 80% is present. Always include one for short audio.
    size = op("Shape", "shape", frames)
    length = op("Gather", "length", size, 0)
    limit = op("Sub", "limit", length, 127)
    stop = op("Max", "stop", limit, 1)
    starts = op("Range", "starts", 0, stop, 77)
    offsets = op("Unsqueeze", "offsets", starts, [0])
    indices = op("Add", "indices", offsets, np.arange(160, dtype=np.int64)[:, None])
    padded = op("Pad", "pad", frames, [0, 0, 160, 0])
    state = op("Gather", "windows", padded, indices)

    # Weight the overlapping LSTM windows by active time. Count each actual
    # 10 ms frame just once for confidence, excluding any end padding.
    energy = op("ReduceSum", "energy", frames, [1], keepdims=0)
    average = op("ReduceMean", "average", energy, [0], keepdims=0)
    relative = op("Mul", "relative", average, np.float32(0.04))
    floor = op("Max", "floor", relative, np.float32(1e-5))
    active = op("Greater", "active", energy, floor)
    mask = op("Cast", "mask", active, to=TensorProto.FLOAT)
    extended = op("Pad", "extended", mask, [0, 160])
    activity = op("Gather", "activity", extended, indices)
    support = op("ReduceMean", "support", activity, [0], keepdims=0)
    weights_per_window = op("Unsqueeze", "weights", support, [1])

    def gates(key):
        # PyTorch orders gates i,f,g,o. ONNX orders them i,o,f,c.
        i, f, g, o = np.split(weights[key], 4)
        return np.concatenate([i, o, f, g])[None, ...]

    for layer in range(3):
        bias = np.concatenate([gates(f"lstm.bias_{k}_l{layer}") for k in ("ih", "hh")], axis=1)
        seq = op("LSTM", f"lstm{layer}", state, gates(f"lstm.weight_ih_l{layer}"),
                 gates(f"lstm.weight_hh_l{layer}"), bias, hidden_size=256)
        state = op("Squeeze", f"state{layer}", seq, [1])

    hidden = op("Gather", "hidden", state, -1)
    projected = op("Gemm", "projected", hidden, weights["proj.weight"], weights["proj.bias"], transB=1)
    positive = op("Relu", "positive", projected)
    embeddings = op("LpNormalization", "partials", positive, axis=1)
    supported = op("Mul", "supported", embeddings, weights_per_window)
    mean = op("ReduceMean", "mean", supported, [0], keepdims=1)
    speaker = op("LpNormalization", "speaker", mean, axis=1)
    token = op("MatMul", "token", speaker, projection.T)
    # A clean three-second take still contributes. Full strength requires
    # at least six partials and three seconds of active speech.
    count = op("Size", "count", starts)
    partials = op("Cast", "count_float", count, to=TensorProto.FLOAT)
    coverage = op("Div", "coverage", partials, np.float32(6))
    active_count = op("ReduceSum", "active_count", mask, [0], keepdims=0)
    duration = op("Div", "duration", active_count, np.float32(300))
    confidence = op("Min", "confidence", coverage, duration, np.float32(1))
    weighted = op("Mul", "weighted", token, confidence)
    prompt = op("Add", "prompt", weighted, "/inner/Expand_output_0")
    return nodes, prompt


def restore_speaker(model):
    graph = model.graph
    weights = load(_weights("ve.safetensors", "f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c"))
    # Only cond_enc.spkr_enc.bias and .weight from the pinned 2 GB checkpoint.
    data = _weights("t3_mtl23ls_v3.safetensors",
                    "5ead22fd976b6a8bce920bc14a290f7429aa3daae1f84b0468012fabb50a8db9",
                    "16969896-18022567")
    values = np.frombuffer(data, dtype="<f4")
    bias = next(v for v in graph.initializer if v.name == "/inner/Constant_91_output_0")
    np.testing.assert_array_equal(numpy_helper.to_array(bias).reshape(-1), values[:1024])

    # Keep the short decoder prompt separate from the longer speaker analysis.
    graph.input.append(helper.make_tensor_value_info("speaker_values", TensorProto.FLOAT, [1, "speaker_length"]))
    nodes = list(graph.node)
    outer = next(n for n in nodes if n.name == "/Slice")
    inner = next(n for n in nodes if n.name == "/inner/Slice")
    if outer.input[0] != "audio_values" or inner.input[0] != outer.output[0]:
        raise ValueError("Unexpected speech encoder input layout")
    outer.input[0] = "speaker_values"
    limit = next(v for v in graph.initializer if v.name == outer.input[2])
    limit.CopyFrom(numpy_helper.from_array(np.array([240000], dtype=np.int64), limit.name))
    inner.input[0] = "audio_values"
    prompt = next(n for n in nodes if "audio_features" in n.output)
    voice_nodes, token = _speaker_nodes(graph, "/inner/resampler/Reshape_4_output_0",
                                        weights, values[1024:].reshape(1024, 256))
    prompt.input[0] = token
    index = nodes.index(prompt)
    del graph.node[:]
    graph.node.extend(nodes[:index] + voice_nodes + nodes[index:])
    onnx.checker.check_model(model)
    _verify_speaker(model, values[:1024])


def _verify_speaker(model, bias):
    """Changing only the tail must affect both speaker paths, not the short prompt."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    t = np.arange(240000) / 24000
    tone = (0.12 * np.sin(2 * np.pi * 180 * t))[None, :].astype(np.float32)
    changed = tone.copy()
    changed[:, 144000:] = np.random.default_rng(7).normal(0, 0.06, size=96000)
    outputs = ["audio_features", "audio_tokens", "speaker_embeddings", "speaker_features"]
    first, second = [
        session.run(outputs, {"audio_values": tone[:, :144000], "speaker_values": samples})
        for samples in (tone, changed)
    ]
    if not all(np.isfinite(x).all() for x in first + second):
        raise ValueError("Non-finite voice encoder output")
    if np.allclose(first[0][:, 0], second[0][:, 0]) or np.allclose(first[2], second[2]):
        raise ValueError("Speaker conditioning ignores the reference after six seconds")
    np.testing.assert_array_equal(first[0][:, 1:], second[0][:, 1:])
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[3], second[3])
    # Similarity probes can skip most of the unrelated speech-token input.
    probe, = session.run(["speaker_embeddings"], {"audio_values": tone[:, :12000], "speaker_values": tone})
    np.testing.assert_allclose(probe, first[2], rtol=1e-5, atol=1e-6)
    short = tone[:, :84000]
    features, = session.run(["audio_features"], {"audio_values": short, "speaker_values": short})
    if not np.isfinite(features).all() or np.allclose(features[0, 0], bias):
        raise ValueError("Short active references lost the T3 speaker token")
    sparse = short.copy()
    sparse[:, 12000:] = 0
    reduced, = session.run(["audio_features"], {"audio_values": short, "speaker_values": sparse})
    if not np.linalg.norm(reduced[0, 0] - bias) < np.linalg.norm(features[0, 0] - bias):
        raise ValueError("Inactive frames inflated speaker confidence")
    tokens, = session.run(["audio_tokens"], {"audio_values": tone[:, :192000], "speaker_values": tone})
    short_probe, = session.run(["audio_tokens"], {"audio_values": tone[:, :192000], "speaker_values": tone[:, :12000]})
    np.testing.assert_array_equal(short_probe, tokens)
    if tokens.shape != (1, 200):
        raise ValueError("Eight-second source truncated during voice conversion")
    print("Verified T3 and decoder speaker conditioning", flush=True)
