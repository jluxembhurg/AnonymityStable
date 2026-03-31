import onnxruntime as ort

def probe(path):
    print(f"Probing {path}...")
    try:
        session = ort.InferenceSession(path)
        for i, input in enumerate(session.get_inputs()):
            print(f"Input {i}: {input.name}, Shape: {input.shape}, Type: {input.type}")
        for i, output in enumerate(session.get_outputs()):
            print(f"Output {i}: {output.name}, Shape: {output.shape}, Type: {output.type}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    probe("models/face_yolov8n.onnx")
    # Also probe the old one if it exists
    import os
    if os.path.exists("models/yolov8n-face.onnx"):
        probe("models/yolov8n-face.onnx")
