import os

import onnx
from onnx import TensorProto, helper

from scripts.download_model import inspect_onnx, write_config


def test_inspect_and_write_config(tmp_path):
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["pixel_values"], ["logits"])],
            "tiny",
            [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["batch", 3, 224, 224])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2])],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model_path = tmp_path / "model.onnx"
    onnx.save(model, str(model_path))
    info = inspect_onnx(model_path)
    assert info["input_name"] == "pixel_values"
    assert info["input_dims"] == [3, 224, 224]
    assert info["input_dtype"] == "TYPE_FP32"
    assert info["output_name"] == "logits"
    assert info["output_dims"] == [2]

    cfg_path = tmp_path / "config.pbtxt"
    write_config(cfg_path, "smogy_detector", 16, info, "4,8", 200)
    text = cfg_path.read_text(encoding="utf-8")
    assert 'backend: "onnxruntime"' in text
    assert "max_batch_size: 16" in text
    assert "preferred_batch_size:" in text
    assert "dynamic_batching" in text
    assert "kind: KIND_CPU" in text

    write_config(cfg_path, "smogy_detector", 8, info, "", 50000)
    text = cfg_path.read_text(encoding="utf-8")
    assert "max_batch_size: 8" in text
    assert "preferred_batch_size:" not in text
    assert "max_queue_delay_microseconds: 50000" in text
