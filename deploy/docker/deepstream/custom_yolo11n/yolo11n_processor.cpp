#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <vector>

#include <glib.h>

#include "infer_custom_process.h"
#include "infer_ioptions.h"
#include "nvbufsurface.h"
#include "nvdsmeta.h"
#include "nvdsinfer.h"

namespace dsis = nvdsinferserver;

namespace {

constexpr int MODEL_WIDTH = 640;
constexpr int MODEL_HEIGHT = 640;
constexpr int NUM_CLASSES = 80;
constexpr int NUM_CANDIDATES = 8400;
constexpr int OUTPUT_CHANNELS = 84;

constexpr float CONFIDENCE_THRESHOLD = 0.25f;
constexpr float NMS_IOU_THRESHOLD = 0.45f;

constexpr size_t MAX_PRE_NMS = 1000;
constexpr size_t MAX_DETECTIONS = 300;

constexpr size_t ELEMENTS_PER_IMAGE =
    OUTPUT_CHANNELS * NUM_CANDIDATES;

// Standard Ultralytics COCO class ordering.
const std::array<const char*, NUM_CLASSES> CLASS_NAMES = {
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass",
    "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

struct Detection {
    uint32_t classId;
    float confidence;

    float x1;
    float y1;
    float x2;
    float y2;
};

float intersectionOverUnion(
    const Detection& a,
    const Detection& b
) {
    const float left = std::max(a.x1, b.x1);
    const float top = std::max(a.y1, b.y1);

    const float right = std::min(a.x2, b.x2);
    const float bottom = std::min(a.y2, b.y2);

    const float width = std::max(0.0f, right - left);
    const float height = std::max(0.0f, bottom - top);

    const float intersection = width * height;

    const float areaA =
        std::max(0.0f, a.x2 - a.x1) *
        std::max(0.0f, a.y2 - a.y1);

    const float areaB =
        std::max(0.0f, b.x2 - b.x1) *
        std::max(0.0f, b.y2 - b.y1);

    const float unionArea = areaA + areaB - intersection;

    if (unionArea <= 0.0f)
        return 0.0f;

    return intersection / unionArea;
}

// Class-aware Non-Maximum Suppression.
std::vector<Detection> applyNMS(
    std::vector<Detection>& candidates
) {
    std::sort(
        candidates.begin(),
        candidates.end(),
        [](const Detection& a, const Detection& b) {
            return a.confidence > b.confidence;
        }
    );

    if (candidates.size() > MAX_PRE_NMS)
        candidates.resize(MAX_PRE_NMS);

    std::vector<Detection> results;

    std::vector<uint8_t> suppressed(
        candidates.size(), 0
    );

    for (size_t i = 0; i < candidates.size(); ++i) {

        if (suppressed[i])
            continue;

        results.push_back(candidates[i]);

        if (results.size() >= MAX_DETECTIONS)
            break;

        for (size_t j = i + 1; j < candidates.size(); ++j) {

            if (suppressed[j])
                continue;

            // Suppress only detections belonging to
            // the same class.
            if (candidates[i].classId != candidates[j].classId)
                continue;

            const float iou = intersectionOverUnion(
                candidates[i],
                candidates[j]
            );

            if (iou > NMS_IOU_THRESHOLD)
                suppressed[j] = 1;
        }
    }

    return results;
}

// Decode YOLO11n output.
//
// Tensor layout:
// [1, 84, 8400]
//
// Channels:
// 0: cx
// 1: cy
// 2: width
// 3: height
// 4-83: 80 class confidence scores
//
// There is no separate objectness channel.
std::vector<Detection> decodeYOLO11n(
    const float* output,
    uint32_t frameWidth,
    uint32_t frameHeight
) {
    std::vector<Detection> candidates;

    if (!output || frameWidth == 0 || frameHeight == 0)
        return candidates;

    // Match DeepStream's configured aspect-ratio-preserving
    // symmetric padding.
    const float scale = std::min(
        static_cast<float>(MODEL_WIDTH) / frameWidth,
        static_cast<float>(MODEL_HEIGHT) / frameHeight
    );

    const float resizedWidth =
        std::round(frameWidth * scale);

    const float resizedHeight =
        std::round(frameHeight * scale);

    const float padX =
        (MODEL_WIDTH - resizedWidth) / 2.0f;

    const float padY =
        (MODEL_HEIGHT - resizedHeight) / 2.0f;

    for (int i = 0; i < NUM_CANDIDATES; ++i) {

        // Find the highest-scoring class.
        float bestConfidence = 0.0f;
        int bestClass = -1;

        for (int c = 0; c < NUM_CLASSES; ++c) {

            const float score =
                output[(4 + c) * NUM_CANDIDATES + i];

            if (!std::isfinite(score))
                continue;

            if (score > bestConfidence) {
                bestConfidence = score;
                bestClass = c;
            }
        }

        if (bestClass < 0 ||
            bestConfidence < CONFIDENCE_THRESHOLD)
            continue;

        // Decode center-format bounding box.
        const float cx =
            output[0 * NUM_CANDIDATES + i];

        const float cy =
            output[1 * NUM_CANDIDATES + i];

        const float width =
            output[2 * NUM_CANDIDATES + i];

        const float height =
            output[3 * NUM_CANDIDATES + i];

        if (!std::isfinite(cx) ||
            !std::isfinite(cy) ||
            !std::isfinite(width) ||
            !std::isfinite(height))
            continue;

        if (width <= 0.0f || height <= 0.0f)
            continue;

        // Convert from center coordinates to corners.
        float x1 = cx - width / 2.0f;
        float y1 = cy - height / 2.0f;
        float x2 = cx + width / 2.0f;
        float y2 = cy + height / 2.0f;

        // Remove letterbox padding and restore
        // original video coordinates.
        x1 = (x1 - padX) / scale;
        y1 = (y1 - padY) / scale;

        x2 = (x2 - padX) / scale;
        y2 = (y2 - padY) / scale;

        // Clip to original frame boundaries.
        x1 = std::max(0.0f,
            std::min(x1, static_cast<float>(frameWidth)));

        y1 = std::max(0.0f,
            std::min(y1, static_cast<float>(frameHeight)));

        x2 = std::max(0.0f,
            std::min(x2, static_cast<float>(frameWidth)));

        y2 = std::max(0.0f,
            std::min(y2, static_cast<float>(frameHeight)));

        if (x2 <= x1 || y2 <= y1)
            continue;

        Detection detection{};

        detection.classId =
            static_cast<uint32_t>(bestClass);

        detection.confidence = bestConfidence;

        detection.x1 = x1;
        detection.y1 = y1;
        detection.x2 = x2;
        detection.y2 = y2;

        candidates.push_back(detection);
    }

    return applyNMS(candidates);
}

} // namespace


class Yolo11nProcessor final :
    public dsis::IInferCustomProcessor {

public:

    ~Yolo11nProcessor() override = default;

    bool requireInferLoop() const override {
        return false;
    }

    // YOLO11n has only one input tensor: images.
    // No additional input processing is necessary.
    NvDsInferStatus extraInputProcess(
        const std::vector<dsis::IBatchBuffer*>& primaryInputs,
        std::vector<dsis::IBatchBuffer*>& extraInputs,
        const dsis::IOptions* options
    ) override {

        (void)primaryInputs;
        (void)options;

        if (!extraInputs.empty()) {
            fprintf(
                stderr,
                "[YOLO11N] Unexpected additional input tensors.\n"
            );

            return NVDSINFER_INVALID_PARAMS;
        }

        return NVDSINFER_SUCCESS;
    }

    NvDsInferStatus inferenceDone(
        const dsis::IBatchArray* outputs,
        const dsis::IOptions* inOptions
    ) override {

        if (!outputs || !inOptions)
            return NVDSINFER_INVALID_PARAMS;

        try {

            // Retrieve stream IDs.
            std::vector<uint64_t> streamIds;

            if (
                inOptions->getValueArray(
                    OPTION_NVDS_SREAM_IDS,
                    streamIds
                ) != NVDSINFER_SUCCESS
            ) {
                return NVDSINFER_INVALID_PARAMS;
            }

            if (streamIds.empty())
                return NVDSINFER_INVALID_PARAMS;

            // Locate output0.
            const dsis::IBatchBuffer* outputTensor = nullptr;

            for (
                uint32_t i = 0;
                i < outputs->getSize();
                ++i
            ) {

                const auto* tensor = outputs->getBuffer(i);

                if (!tensor)
                    continue;

                const auto& desc = tensor->getBufDesc();

                fprintf(
                    stdout,
                    "[YOLO11N] Output: %s\n",
                    desc.name.c_str()
                );

                if (desc.name == "output0") {
                    outputTensor = tensor;
                    break;
                }
            }

            if (!outputTensor) {

                fprintf(
                    stderr,
                    "[YOLO11N] Tensor output0 not found.\n"
                );

                return NVDSINFER_OUTPUT_PARSING_FAILED;
            }

            const auto& desc =
                outputTensor->getBufDesc();

            // Validate tensor type.
            if (desc.dataType != dsis::InferDataType::kFp32) {

                fprintf(
                    stderr,
                    "[YOLO11N] Expected FP32 output tensor.\n"
                );

                return NVDSINFER_OUTPUT_PARSING_FAILED;
            }

            // Only CPU-accessible memory is supported here.
            if (
                desc.memType != dsis::InferMemType::kCpu &&
                desc.memType != dsis::InferMemType::kCpuCuda
            ) {

                fprintf(
                    stderr,
                    "[YOLO11N] Output is not CPU-accessible. "
                    "Configure output_mem_type: MEMORY_TYPE_CPU.\n"
                );

                return NVDSINFER_OUTPUT_PARSING_FAILED;
            }

            // Validate output dimensions.
            if (
                desc.dims.numDims != 3 ||
                desc.dims.d[1] != OUTPUT_CHANNELS ||
                desc.dims.d[2] != NUM_CANDIDATES
            ) {

                fprintf(
                    stderr,
                    "[YOLO11N] Invalid output shape. "
                    "Expected [B,84,8400].\n"
                );

                return NVDSINFER_OUTPUT_PARSING_FAILED;
            }

            const uint32_t tensorBatch =
                static_cast<uint32_t>(desc.dims.d[0]);

            if (
                tensorBatch == 0 ||
                tensorBatch != streamIds.size()
            ) {

                fprintf(
                    stderr,
                    "[YOLO11N] Tensor batch does not match "
                    "DeepStream stream batch.\n"
                );

                return NVDSINFER_OUTPUT_PARSING_FAILED;
            }

            const size_t expectedBytes =
                tensorBatch *
                ELEMENTS_PER_IMAGE *
                sizeof(float);

            if (
                desc.elementSize != sizeof(float) ||
                outputTensor->getTotalBytes() < expectedBytes
            ) {

                fprintf(
                    stderr,
                    "[YOLO11N] Invalid output buffer size.\n"
                );

                return NVDSINFER_OUTPUT_PARSING_FAILED;
            }

            const float* output =
                static_cast<const float*>(
                    outputTensor->getBufPtr(0)
                );

            if (!output)
                return NVDSINFER_OUTPUT_PARSING_FAILED;

            // Process each batch entry.
            for (
                uint32_t batchIdx = 0;
                batchIdx < tensorBatch;
                ++batchIdx
            ) {

                uint32_t frameWidth = 0;
                uint32_t frameHeight = 0;

                if (!getFrameDimensions(
                    inOptions,
                    batchIdx,
                    frameWidth,
                    frameHeight
                )) {

                    fprintf(
                        stderr,
                        "[YOLO11N] Cannot obtain frame dimensions.\n"
                    );

                    return NVDSINFER_INVALID_PARAMS;
                }

                const float* frameOutput =
                    output + batchIdx * ELEMENTS_PER_IMAGE;

                const auto detections = decodeYOLO11n(
                    frameOutput,
                    frameWidth,
                    frameHeight
                );

                std::vector<NvDsInferObjectDetectionInfo> objects;

                objects.reserve(detections.size());

                for (const auto& detection : detections) {

                    NvDsInferObjectDetectionInfo obj{};

                    obj.classId = detection.classId;

                    obj.detectionConfidence =
                        detection.confidence;

                    obj.left = detection.x1;
                    obj.top = detection.y1;

                    obj.width =
                        detection.x2 - detection.x1;

                    obj.height =
                        detection.y2 - detection.y1;

                    objects.push_back(obj);
                }

                fprintf(
                    stdout,
                    "[YOLO11N] Stream %llu | "
                    "Detections: %zu\n",
                    static_cast<unsigned long long>(
                        streamIds[batchIdx]
                    ),
                    objects.size()
                );

                fflush(stdout);

                const NvDsInferStatus status =
                    attachObjectMetadata(
                        inOptions,
                        objects,
                        batchIdx
                    );

                if (status != NVDSINFER_SUCCESS)
                    return status;
            }

            return NVDSINFER_SUCCESS;

        } catch (const std::exception& e) {

            fprintf(
                stderr,
                "[YOLO11N] Exception: %s\n",
                e.what()
            );

            return NVDSINFER_CUSTOM_LIB_FAILED;

        } catch (...) {

            fprintf(
                stderr,
                "[YOLO11N] Unknown exception.\n"
            );

            return NVDSINFER_CUSTOM_LIB_FAILED;
        }
    }

    void notifyError(NvDsInferStatus status) override {

        fprintf(
            stderr,
            "[YOLO11N] Inference error: status=%d\n",
            
            static_cast<int>(status)
        );
    }


private:

    bool getFrameDimensions(
        const dsis::IOptions* options,
        uint32_t batchIdx,
        uint32_t& width,
        uint32_t& height
    ) {

        std::vector<NvBufSurfaceParams*> surfaces;

        if (
            !options->hasValue(
                OPTION_NVDS_BUF_SURFACE_PARAMS_LIST
            )
        ) {
            return false;
        }

        if (
            options->getValueArray(
                OPTION_NVDS_BUF_SURFACE_PARAMS_LIST,
                surfaces
            ) != NVDSINFER_SUCCESS
        ) {
            return false;
        }

        if (
            batchIdx >= surfaces.size() ||
            surfaces[batchIdx] == nullptr
        ) {
            return false;
        }

        width = surfaces[batchIdx]->width;
        height = surfaces[batchIdx]->height;

        return width > 0 && height > 0;
    }


    NvDsInferStatus attachObjectMetadata(
        const dsis::IOptions* options,
        const std::vector<NvDsInferObjectDetectionInfo>& objects,
        uint32_t batchIdx
    ) {

        if (!options)
            return NVDSINFER_INVALID_PARAMS;

        NvDsBatchMeta* batchMeta = nullptr;

        if (
            !options->hasValue(OPTION_NVDS_BATCH_META) ||
            options->getObj(
                OPTION_NVDS_BATCH_META,
                batchMeta
            ) != NVDSINFER_SUCCESS ||
            !batchMeta
        ) {
            return NVDSINFER_INVALID_PARAMS;
        }

        std::vector<NvDsFrameMeta*> frameMetaList;

        if (
            !options->hasValue(OPTION_NVDS_FRAME_META_LIST) ||
            options->getValueArray(
                OPTION_NVDS_FRAME_META_LIST,
                frameMetaList
            ) != NVDSINFER_SUCCESS
        ) {
            return NVDSINFER_INVALID_PARAMS;
        }

        if (
            batchIdx >= frameMetaList.size() ||
            frameMetaList[batchIdx] == nullptr
        ) {
            return NVDSINFER_INVALID_PARAMS;
        }

        int64_t uniqueId = 0;

        if (options->hasValue(OPTION_NVDS_UNIQUE_ID)) {

            if (
                options->getInt(
                    OPTION_NVDS_UNIQUE_ID,
                    uniqueId
                ) != NVDSINFER_SUCCESS
            ) {
                return NVDSINFER_INVALID_PARAMS;
            }
        }

        NvDsFrameMeta* frameMeta =
            frameMetaList[batchIdx];

        for (const auto& obj : objects) {

            if (obj.classId >= CLASS_NAMES.size())
                continue;

            NvDsObjectMeta* objMeta =
                nvds_acquire_obj_meta_from_pool(batchMeta);

            if (!objMeta)
                return NVDSINFER_RESOURCE_ERROR;

            objMeta->unique_component_id =
                static_cast<uint32_t>(uniqueId);

            objMeta->confidence =
                obj.detectionConfidence;

            objMeta->object_id = UNTRACKED_OBJECT_ID;

            objMeta->class_id = obj.classId;

            // Bounding box.
            NvOSD_RectParams& rect =
                objMeta->rect_params;

            rect.left = obj.left;
            rect.top = obj.top;
            rect.width = obj.width;
            rect.height = obj.height;

            rect.border_width = 3;
            rect.has_bg_color = 0;

            rect.border_color.red = 1.0f;
            rect.border_color.green = 0.0f;
            rect.border_color.blue = 0.0f;
            rect.border_color.alpha = 1.0f;

            // Label and confidence.
            char label[128];

            std::snprintf(
                label,
                sizeof(label),
                "%s %.2f",
                CLASS_NAMES[obj.classId],
                obj.detectionConfidence
            );

            std::snprintf(
                objMeta->obj_label,
                MAX_LABEL_SIZE,
                "%s",
                CLASS_NAMES[obj.classId]
            );

            NvOSD_TextParams& text =
                objMeta->text_params;

            text.display_text = g_strdup(label);

            text.x_offset = static_cast<gint>(rect.left);

            text.y_offset = std::max(
                0,
                static_cast<gint>(rect.top) - 10
            );

            text.set_bg_clr = 1;

            text.text_bg_clr.red = 0.0f;
            text.text_bg_clr.green = 0.0f;
            text.text_bg_clr.blue = 0.0f;
            text.text_bg_clr.alpha = 1.0f;

            text.font_params.font_name =
                const_cast<gchar*>("Serif");

            text.font_params.font_size = 11;

            text.font_params.font_color.red = 1.0f;
            text.font_params.font_color.green = 1.0f;
            text.font_params.font_color.blue = 1.0f;
            text.font_params.font_color.alpha = 1.0f;

            nvds_acquire_meta_lock(batchMeta);

            nvds_add_obj_meta_to_frame(
                frameMeta,
                objMeta,
                nullptr
            );

            nvds_release_meta_lock(batchMeta);
        }

        // Mark inference complete even if no objects
        // were detected in this frame.
        nvds_acquire_meta_lock(batchMeta);

        frameMeta->bInferDone = TRUE;

        nvds_release_meta_lock(batchMeta);

        return NVDSINFER_SUCCESS;
    }
};


// NVIDIA custom processor entry point.
extern "C" {

dsis::IInferCustomProcessor*
CreateInferServerCustomProcess(
    const char* config,
    uint32_t configLen
) {

    (void)config;
    (void)configLen;

    return new (std::nothrow) Yolo11nProcessor();
}

}
