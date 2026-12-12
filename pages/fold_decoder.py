"""Fold repeated denoising steps of the pinned Chatterbox decoder into an ONNX loop."""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def _live_nodes(nodes):
    required = {nodes[-1].output[0]}
    for node in reversed(nodes):
        if required.intersection(node.output):
            required.update(node.input)
    return [node for node in nodes if required.intersection(node.output)]


def _match_steps(steps):
    # The browser always passes a single utterance. The batch-size branch is
    # therefore always Squeeze, including inside the final denoising step.
    for step in steps:
        for node in step:
            if node.op_type == "If":
                squeeze = next(a.g.node[0] for a in node.attribute if a.name == "then_branch")
                assert squeeze.op_type == "Squeeze" and squeeze.input[0] == step[0].input[0]
                node.CopyFrom(helper.make_node("Squeeze", squeeze.input, node.output))

    # The last step omits shape calculations that feed only the next step.
    # Match the live dataflow and recover each input's value at every iteration.
    bindings = {}
    for group in zip(*(_live_nodes(step) for step in steps), strict=True):
        first = group[0]
        assert all(n.op_type == first.op_type and n.attribute == first.attribute for n in group)
        for names in zip(*[list(n.input) + list(n.output) for n in group], strict=True):
            if bindings.setdefault(names[0], names) != names:
                raise ValueError(f"Inconsistent decoder step input: {names[0]}")

    return bindings


def _fold_decoder(graph):
    # Each projection ends with a pair of slices, guidance and an Euler update.
    # The first step also builds shared masks and shapes. Keep it outside the loop.
    nodes = list(graph.node)
    tail = ["Slice", "Slice", "Mul", "Mul", "Sub", "Mul", "Add"]
    ends = []
    for i, node in enumerate(nodes):
        if node.name.startswith("/final_proj") and node.op_type == "Conv":
            end = i + 1 + len(tail)
            assert [n.op_type for n in nodes[i + 1:end]] == tail
            ends.append(end)
    assert len(ends) == 10
    prefix, suffix = nodes[:ends[0]], nodes[ends[-1]:]
    steps = [nodes[a:b] for a, b in zip(ends, ends[1:])]
    latent = prefix[-1].output[0]
    for inp in graph.input:
        inp.type.tensor_type.shape.dim[0].dim_value = 1
    bindings = _match_steps(steps)
    template = steps[0]
    internal = {x for n in template for x in n.output}
    by_name = {v.name: v for v in graph.value_info}
    initializers = {v.name: v for v in graph.initializer}
    count = len(steps)
    tensor = helper.make_tensor_value_info
    iteration = "denoise_index"
    inputs = [tensor(iteration, TensorProto.INT64, []), tensor("running", TensorProto.BOOL, [])]
    outputs = [tensor("continue", TensorProto.BOOL, [])]
    body = [helper.make_node("Identity", ["running"], ["continue"])]
    start = ["steps", "start"]
    finish = []
    rename = {}
    graph.initializer.extend([
        numpy_helper.from_array(np.array(count, dtype=np.int64), "steps"),
        numpy_helper.from_array(np.array(True), "start"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "axis0"),
    ])
    replaced = set()
    for key, names in bindings.items():
        if key in internal or len(set(names)) == 1:
            continue
        local = "loop_input_" + str(len(rename))
        rename[key] = local
        if names[1] in internal:
            # Carry the latent and all indexing tensors required by the next step.
            assert all(x in {v for n in step for v in n.output} for x, step in zip(names[1:], steps[:-1], strict=True))
            value = by_name[names[1]].type.tensor_type
            shape = [d.dim_value or None for d in value.shape.dim]
            inputs.append(tensor(local, value.elem_type, shape))
            outputs.append(tensor(names[1], value.elem_type, shape))
            start.append(key)
            finish.append(steps[-1][-1].output[0] if key == latent else local + "_out")
        else:
            # Index the exact time embedding, step size and masks for each step.
            table = local + "_table"
            if key in initializers:
                values = np.stack([numpy_helper.to_array(initializers[x]) for x in names])
                graph.initializer.append(numpy_helper.from_array(values, table))
                replaced.update(names)
            else:
                rows = [local + "_row_" + str(i) for i in range(count)]
                for name, row in zip(names, rows):
                    prefix.append(helper.make_node("Unsqueeze", [name, "axis0"], [row]))
                prefix.append(helper.make_node("Concat", rows, [table], axis=0))
            body.append(helper.make_node("Gather", [table, iteration], [local], axis=0))

    for node in template:
        for i, name in enumerate(node.input):
            node.input[i] = rename.get(name, name)
    loop = helper.make_graph(body + template, "denoise", inputs, outputs)
    del graph.node[:]
    del graph.value_info[:]
    graph.node.extend(prefix + [helper.make_node("Loop", start, finish, body=loop)] + suffix)
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in replaced:
            del graph.initializer[i]


def _expose_guidance(graph):
    """Use the same classifier-free guidance scale in all ten Euler steps."""
    # The pinned graph shares the two coefficients between the first step
    # and the loop. Only rewire the guidance pair after each final projection.
    weights = {w.name: w for w in graph.initializer}
    replaced = set()
    loop = next(n for n in graph.node if n.op_type == "Loop")
    body = next(a.g for a in loop.attribute if a.name == "body")
    for block in (graph, body):
        index, = (i for i, n in enumerate(block.node)
                  if n.name.startswith("/final_proj") and n.op_type == "Conv")
        positive, negative, subtract = block.node[index + 3:index + 6]
        assert (positive.op_type, negative.op_type, subtract.op_type) == ("Mul", "Mul", "Sub")
        assert list(subtract.input) == [positive.output[0], negative.output[0]]
        for node, expected, name in ((positive, 1.7, "guided_weight"), (negative, 0.7, "guidance")):
            np.testing.assert_array_equal(numpy_helper.to_array(weights[node.input[1]]), np.float32(expected))
            replaced.add(node.input[1])
            node.input[1] = name
    for i in reversed(range(len(graph.initializer))):
        if graph.initializer[i].name in replaced:
            del graph.initializer[i]
    graph.input.append(helper.make_tensor_value_info("guidance", TensorProto.FLOAT, []))
    graph.initializer.append(numpy_helper.from_array(np.array(1, dtype=np.float32), "unit_weight"))
    graph.node.insert(0, helper.make_node("Add", ["unit_weight", "guidance"], ["guided_weight"]))


def _probe(model, cases):
    # Set seeds only on the temporary test graph. Production keeps fresh noise.
    random_nodes = [n for n in model.graph.node if n.op_type.startswith("Random")]
    for node in random_nodes:
        node.attribute.append(helper.make_attribute("seed", 1234.0))
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    for node in random_nodes:
        del node.attribute[-1]
    return [session.run(["waveform"], case)[0] for case in cases]


def optimize_decoder(path):
    """Refuse to package a graph that changes the reference decoder's samples."""
    model = onnx.load(path)
    rng = np.random.default_rng(2026)
    cases = [
        {
            "speech_tokens": rng.integers(0, 6561, (1, tokens), dtype=np.int64),
            "speaker_embeddings": rng.normal(0, 0.05, (1, 192)).astype(np.float32),
            "speaker_features": rng.normal(-3, 1, (1, frames, 80)).astype(np.float32),
        }
        for tokens, frames in [(63, 80), (170, 230)]
    ]
    original = _probe(model, cases)
    _fold_decoder(model.graph)
    _expose_guidance(model.graph)
    for case in cases:
        case["guidance"] = np.array(0.7, dtype=np.float32)
    onnx.checker.check_model(model)
    outputs = _probe(model, cases + [dict(cases[0], guidance=np.array(0.9, dtype=np.float32))])
    guided = outputs.pop()
    assert guided.shape == original[0].shape and np.isfinite(guided).all()
    for expected, actual in zip(original, outputs, strict=True):
        assert actual.size and np.isfinite(actual).all()
        np.testing.assert_array_equal(expected, actual)
    onnx.save_model(model, path)
    print("Verified sample parity for both decoder probes", flush=True)
