from huggingface_hub import hf_hub_download

# This is the 12MB version with 5-point landmarks (Eyes, Nose, Mouth)
# Essential for the 'Subject Locked' stabilization
try:
    model_path = hf_hub_download(
        repo_id="deepghs/yolo-face",
        filename="yolov8n-face/model.onnx",
        local_dir="."
    )
    # Rename it so it's easier for your agent to find
    import os
    if os.path.exists("yolov8n-face/model.onnx"):
        os.rename("yolov8n-face/model.onnx", "face_yolov8n.onnx")
        print("✅ Success! face_yolov8n.onnx is ready for VloggerGuard.")
    else:
        print("✅ Success! Model is in the yolov8n-face folder.")

except Exception as e:
    print(f"❌ Error: {e}")