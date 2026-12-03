import sys
import time

import cv2
import numpy as np
import tritonclient.http as httpclient

MODEL_NAME = "yolo11n"
SERVER_URL = "127.0.0.1:8000"

IMAGE_SIZE = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]


def preprocess(image):
    h, w = image.shape[:2]

    scale = min(IMAGE_SIZE / h, IMAGE_SIZE / w)

    new_w = round(w * scale)
    new_h = round(h * scale)

    resized = cv2.resize(image, (new_w, new_h))

    dw = (IMAGE_SIZE - new_w) / 2
    dh = (IMAGE_SIZE - new_h) / 2

    left = round(dw - 0.1)
    right = round(dw + 0.1)
    top = round(dh - 0.1)
    bottom = round(dh + 0.1)

    padded = cv2.copyMakeBorder(
        resized,
        top, bottom, left, right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114)
    )

    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

    tensor = rgb.transpose(2, 0, 1)
    tensor = np.expand_dims(tensor, axis=0)

    tensor = np.ascontiguousarray(
        tensor.astype(np.float32) / 255.0
    )

    return tensor, scale, left, top


def postprocess(output, scale, pad_x, pad_y, original_shape):
    predictions = output[0].T

    boxes = predictions[:, :4]
    class_scores = predictions[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)

    h, w = original_shape[:2]
    detections = []

    for class_id in np.unique(class_ids):
        indices = np.where(
            (class_ids == class_id) &
            (confidences >= CONF_THRESHOLD)
        )[0]

        if len(indices) == 0:
            continue

        selected = boxes[indices]

        xywh = [
            [
                float(cx - bw / 2),
                float(cy - bh / 2),
                float(bw),
                float(bh)
            ]
            for cx, cy, bw, bh in selected
        ]

        scores = confidences[indices].tolist()

        keep = cv2.dnn.NMSBoxes(
            xywh,
            scores,
            CONF_THRESHOLD,
            IOU_THRESHOLD
        )

        for index in np.array(keep).reshape(-1):
            original_index = indices[int(index)]

            cx, cy, bw, bh = boxes[original_index]

            x1 = int((cx - bw / 2 - pad_x) / scale)
            y1 = int((cy - bh / 2 - pad_y) / scale)
            x2 = int((cx + bw / 2 - pad_x) / scale)
            y2 = int((cy + bh / 2 - pad_y) / scale)

            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            detections.append({
                "class_id": int(class_id),
                "class_name": COCO_NAMES[int(class_id)],
                "confidence": float(confidences[original_index]),
                "box": [x1, y1, x2, y2]
            })

    return detections


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else \
        "tests/assets/bus.jpg"

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    print("========== TRITON CONNECTION ==========")

    client = httpclient.InferenceServerClient(
        url=SERVER_URL
    )

    if not client.is_server_live():
        raise RuntimeError("Triton server is not live")

    if not client.is_model_ready(MODEL_NAME):
        raise RuntimeError("YOLO11n is not ready")

    print("Triton: CONNECTED")
    print("Model:", MODEL_NAME)

    tensor, scale, pad_x, pad_y = preprocess(image)

    infer_input = httpclient.InferInput(
        "images",
        tensor.shape,
        "FP32"
    )

    infer_input.set_data_from_numpy(tensor)

    infer_output = httpclient.InferRequestedOutput(
        "output0"
    )

    print("========== INFERENCE ==========")

    start = time.perf_counter()

    result = client.infer(
        model_name=MODEL_NAME,
        inputs=[infer_input],
        outputs=[infer_output]
    )

    elapsed = (time.perf_counter() - start) * 1000

    output = result.as_numpy("output0")

    print("Output shape:", output.shape)
    print(f"HTTP inference time: {elapsed:.2f} ms")

    detections = postprocess(
        output,
        scale,
        pad_x,
        pad_y,
        image.shape
    )

    print("========== DETECTIONS ==========")
    print("Total detections:", len(detections))

    for detection in sorted(
        detections,
        key=lambda x: x["confidence"],
        reverse=True
    ):
        print(
            f"{detection['class_name']:15s} "
            f"{detection['confidence']:.3f} "
            f"{detection['box']}"
        )

        x1, y1, x2, y2 = detection["box"]

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = (
            f"{detection['class_name']} "
            f"{detection['confidence']:.2f}"
        )

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    output_path = "tests/output/bus_detections.jpg"

    cv2.imwrite(output_path, image)

    print("Annotated image:", output_path)
    print("INFERENCE TEST COMPLETED")


if __name__ == "__main__":
    main()
