#include <gst/gst.h>
#include "gstnvdsmeta.h"
#include "nvdsmeta.h"
#include "event_rules.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

constexpr double FRAME_WIDTH = 1280.0;
constexpr double FRAME_HEIGHT = 720.0;

std::atomic<uint64_t> processed_frames{0};
std::atomic<uint64_t> inferred_frames{0};
std::atomic<uint64_t> detection_frames{0};
std::atomic<uint64_t> detected_objects{0};
std::atomic<uint64_t> generated_events{0};
std::atomic<uint64_t> suppressed_events{0};

EventRules event_rules;


// =========================================================
// Detection metadata probe
// =========================================================

static GstPadProbeReturn detection_probe(
    GstPad* pad,
    GstPadProbeInfo* info,
    gpointer user_data
)
{
    GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);

    if (!buffer)
        return GST_PAD_PROBE_OK;

    NvDsBatchMeta* batch_meta =
        gst_buffer_get_nvds_batch_meta(buffer);

    if (!batch_meta)
        return GST_PAD_PROBE_OK;

    for (
        NvDsMetaList* frame_node = batch_meta->frame_meta_list;
        frame_node != nullptr;
        frame_node = frame_node->next
    )
    {
        auto* frame = static_cast<NvDsFrameMeta*>(
            frame_node->data
        );

        processed_frames++;

        if (!frame->bInferDone)
            continue;

        inferred_frames++;

        if (!frame->obj_meta_list)
            continue;

        std::ostringstream json;

        json << std::fixed << std::setprecision(6);

        json << "{"
             << "\"camera_id\":\"camera_01\","
             << "\"model_id\":\"model_1\","
             << "\"frame_number\":" << frame->frame_num << ","
             << "\"source_id\":" << frame->source_id << ","
             << "\"buffer_pts_ns\":";

        if (GST_CLOCK_TIME_IS_VALID(frame->buf_pts))
            json << frame->buf_pts;
        else
            json << "null";

        json << ",\"model_output\":{"
             << "\"frame_width\":1280,"
             << "\"frame_height\":720,"
             << "\"coordinate_system\":\"normalized_0_to_1\","
             << "\"detections\":[";

        unsigned int object_count = 0;
        bool qualifying_detection = false;

        for (
            NvDsMetaList* object_node = frame->obj_meta_list;
            object_node != nullptr;
            object_node = object_node->next
        )
        {
            auto* object = static_cast<NvDsObjectMeta*>(
                object_node->data
            );

            const auto& rect = object->rect_params;

            if (
                !std::isfinite(rect.left) ||
                !std::isfinite(rect.top) ||
                !std::isfinite(rect.width) ||
                !std::isfinite(rect.height) ||
                !std::isfinite(object->confidence)
            )
                continue;

            double x1 = std::clamp(
                rect.left / FRAME_WIDTH, 0.0, 1.0
            );

            double y1 = std::clamp(
                rect.top / FRAME_HEIGHT, 0.0, 1.0
            );

            double x2 = std::clamp(
                (rect.left + rect.width) / FRAME_WIDTH,
                0.0, 1.0
            );

            double y2 = std::clamp(
                (rect.top + rect.height) / FRAME_HEIGHT,
                0.0, 1.0
            );

            if (x2 <= x1 || y2 <= y1)
                continue;

            if (object_count > 0)
                json << ",";

            json << "{"
                 << "\"class_id\":" << object->class_id << ","
                 << "\"class_name\":"
                 << std::quoted(object->obj_label) << ","
                 << "\"confidence\":" << object->confidence << ","
                 << "\"bbox\":{"
                 << "\"x\":" << x1 << ","
                 << "\"y\":" << y1 << ","
                 << "\"width\":" << x2 - x1 << ","
                 << "\"height\":" << y2 - y1
                 << "}}";

            object_count++;

            if (event_rules.qualifies(
                    object->class_id,
                    object->confidence))
            {
                qualifying_detection = true;
            }
        }

        json << "]}}";

        if (object_count > 0)
        {
            detection_frames++;
            detected_objects += object_count;

            if (event_rules.should_emit(
                    qualifying_detection))
            {
                generated_events++;

                std::cout << "[EVENT] "
                          << json.str()
                          << std::endl;
            }
            else if (qualifying_detection)
            {
                suppressed_events++;
            }
        }
    }

    return GST_PAD_PROBE_OK;
}


// =========================================================
// DeepStream test pipeline
// =========================================================

int main(int argc, char* argv[])
{
    gst_init(&argc, &argv);

    const char* pipeline_description = R"(

        nvstreammux name=mux
            batch-size=1
            width=1280
            height=720
            live-source=1
            batched-push-timeout=40000

        rtspsrc
            location=rtsp://172.29.40.21:8554/laptop
            protocols=tcp
            latency=100

        ! rtph264depay
        ! h264parse
        ! nvv4l2decoder

        ! nvvideoconvert
        ! video/x-raw,format=NV12
        ! videorate drop-only=true
        ! video/x-raw,framerate=8/1

        ! nvvideoconvert
        ! video/x-raw(memory:NVMM),format=NV12

        ! mux.sink_0

        mux.
        ! nvinferserver
            name=yolo_inference
            config-file-path=/tmp/config_infer_yolo11n.txt

        ! fakesink sync=false

    )";

    GError* error = nullptr;

    GstElement* pipeline = gst_parse_launch(
        pipeline_description,
        &error
    );

    if (!pipeline || error)
    {
        std::cerr << "Pipeline creation failed: "
                  << (error ? error->message : "Unknown error")
                  << std::endl;

        if (error)
            g_error_free(error);

        if (pipeline)
            gst_object_unref(pipeline);

        return 1;
    }

    GstElement* inference = gst_bin_get_by_name(
        GST_BIN(pipeline),
        "yolo_inference"
    );

    if (!inference)
    {
        gst_object_unref(pipeline);
        return 1;
    }

    GstPad* source_pad = gst_element_get_static_pad(
        inference,
        "src"
    );

    if (!source_pad)
    {
        gst_object_unref(inference);
        gst_object_unref(pipeline);
        return 1;
    }

    gst_pad_add_probe(
        source_pad,
        GST_PAD_PROBE_TYPE_BUFFER,
        detection_probe,
        nullptr,
        nullptr
    );

    gst_object_unref(source_pad);
    gst_object_unref(inference);

    std::cerr << "Starting detection metadata test..."
              << std::endl;

    GstBus* bus = gst_element_get_bus(pipeline);

    int exit_code = 0;

    if (
        gst_element_set_state(pipeline, GST_STATE_PLAYING)
        == GST_STATE_CHANGE_FAILURE
    )
    {
        exit_code = 1;
    }

    // Run the diagnostic test for 30 seconds.

    GstMessage* message = gst_bus_timed_pop_filtered(
        bus,
        30 * GST_SECOND,
        static_cast<GstMessageType>(
            GST_MESSAGE_ERROR | GST_MESSAGE_EOS
        )
    );

    if (message)
    {
        if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR)
        {
            GError* gst_error = nullptr;
            gchar* debug = nullptr;

            gst_message_parse_error(
                message, &gst_error, &debug
            );

            std::cerr << "Pipeline error: "
                      << gst_error->message << std::endl;

            if (debug)
                std::cerr << debug << std::endl;

            g_error_free(gst_error);
            g_free(debug);

            exit_code = 1;
        }

        gst_message_unref(message);
    }

    gst_element_set_state(pipeline, GST_STATE_NULL);

    gst_object_unref(bus);
    gst_object_unref(pipeline);

    std::cerr << "\n========== RESULTS ==========\n";
    std::cerr << "Processed frames: "
              << processed_frames.load() << "\n";
    std::cerr << "Inferred frames: "
              << inferred_frames.load() << "\n";
    std::cerr << "Frames with detections: "
              << detection_frames.load() << "\n";
    std::cerr << "Detected objects: "
              << detected_objects.load() << "\n";

    std::cerr << "Generated events: "
              << generated_events.load() << "\\n";

    std::cerr << "Cooldown suppressed: "
              << suppressed_events.load() << "\\n";

    return exit_code;
}
