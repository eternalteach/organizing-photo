"""Make a copy of the YuNet face detector whose input size is not fixed at 640x640.

The original model (OpenCV Zoo, MIT licence) declares a 1x3x640x640 input, but every operation in it
works for any size that is a multiple of 32 (reshapes use -1, upsampling uses scales). OpenCV ignores the
declared size; ONNX Runtime enforces it. This script only renames the input/output dimensions to symbolic
ones, so ONNX Runtime gives the same results as OpenCV at the same image size.

    python tools/make_dynamic_yunet.py
"""
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "photo_organizer" / "models" / "face_detection_yunet_2023mar.onnx"
DST = ROOT / "face_server" / "models" / "face_detection_yunet_2023mar_dynamic.onnx"


def main():
    m = onnx.load(str(SRC))
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "height", "width"
    for out in m.graph.output:
        out.type.tensor_type.shape.dim[1].dim_param = "anchors"
    onnx.checker.check_model(m)
    DST.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(DST))
    print("wrote", DST)


if __name__ == "__main__":
    main()
