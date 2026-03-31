import onnxruntime as ort
import numpy as np

def probe_shapes():
    sess = ort.InferenceSession("models/yolov8n-face.onnx", providers=['CPUExecutionProvider'])
    output_meta = sess.get_outputs()[0]
    input_meta = sess.get_inputs()[0]
    
    print(f"Input: {input_meta.name} {input_meta.shape}")
    print(f"Output: {output_meta.name} {output_meta.shape}")
    
    # Run with dummy input
    dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
    outs = sess.run(None, {input_meta.name: dummy_input})
    print(f"Out[0] shape: {outs[0].shape}")

if __name__ == "__main__":
    probe_shapes()
