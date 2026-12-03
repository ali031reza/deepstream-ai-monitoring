#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/video/video.h>

#include "gstnvdsmeta.h"
#include "nvdsmeta.h"
#include "event_rules.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

volatile std::sig_atomic_t stop_requested = 0;

void handle_signal(int) {
    stop_requested = 1;
}

struct Options {
    std::string rtsp_url;
    std::string infer_config;
    std::string camera_id;
    std::string worker_id;
    std::string source_session_id;
    std::string model_id;
    std::string model_version;
    std::string spool_dir;
    uint64_t assignment_epoch = 0;
    uint64_t config_version = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t fps = 0;
};

struct EventWorkItem {
    std::string event_id;
    std::string event_json;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgb;
};

struct Completion {
    bool done = false;
    bool ok = false;
};

struct PendingItem {
    EventWorkItem item;
    std::shared_ptr<Completion> completion;
};

std::string json_escape(const std::string& value) {
    std::ostringstream out;
    for (unsigned char ch : value) {
        switch (ch) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20) {
                    out << "\\u"
                        << std::hex << std::setw(4)
                        << std::setfill('0')
                        << static_cast<unsigned int>(ch)
                        << std::dec;
                } else {
                    out << static_cast<char>(ch);
                }
        }
    }
    return out.str();
}

std::string utc_timestamp() {
    GDateTime* now = g_date_time_new_now_utc();
    if (!now)
        throw std::runtime_error("Could not obtain UTC timestamp");

    gchar* formatted = g_date_time_format_iso8601(now);
    g_date_time_unref(now);

    if (!formatted)
        throw std::runtime_error("Could not format UTC timestamp");

    std::string result(formatted);
    g_free(formatted);
    return result;
}

void write_all_and_sync(const fs::path& path, const void* data, size_t size) {
    const int fd = ::open(
        path.c_str(),
        O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
        S_IRUSR | S_IWUSR | S_IRGRP
    );

    if (fd < 0) {
        throw std::runtime_error(
            "open failed for " + path.string() + ": " + std::strerror(errno)
        );
    }

    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t written = 0;

    while (written < size) {
        const ssize_t count = ::write(fd, bytes + written, size - written);
        if (count < 0) {
            if (errno == EINTR)
                continue;
            const std::string message =
                "write failed for " + path.string() + ": " + std::strerror(errno);
            ::close(fd);
            throw std::runtime_error(message);
        }
        written += static_cast<size_t>(count);
    }

    if (::fsync(fd) != 0) {
        const std::string message =
            "fsync failed for " + path.string() + ": " + std::strerror(errno);
        ::close(fd);
        throw std::runtime_error(message);
    }

    if (::close(fd) != 0) {
        throw std::runtime_error(
            "close failed for " + path.string() + ": " + std::strerror(errno)
        );
    }
}

void sync_directory(const fs::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0)
        throw std::runtime_error("Could not open directory for fsync: " + path.string());

    const int result = ::fsync(fd);
    const int saved_errno = errno;
    ::close(fd);

    if (result != 0) {
        throw std::runtime_error(
            "Directory fsync failed for " + path.string() + ": " +
            std::strerror(saved_errno)
        );
    }
}

uint64_t directory_size(const fs::path& root) {
    std::error_code ec;
    if (!fs::exists(root, ec) || ec)
        return 0;

    uint64_t total = 0;
    fs::recursive_directory_iterator it(
        root, fs::directory_options::skip_permission_denied, ec
    );
    fs::recursive_directory_iterator end;

    while (!ec && it != end) {
        if (it->is_regular_file(ec) && !ec) {
            const auto size = it->file_size(ec);
            if (!ec)
                total += static_cast<uint64_t>(size);
        }
        it.increment(ec);
    }

    return total;
}

class DurableSpoolWriter {
public:
    explicit DurableSpoolWriter(
        fs::path root,
        size_t queue_capacity = 8,
        uint64_t max_spool_bytes = 10ULL * 1024ULL * 1024ULL * 1024ULL
    )
        : root_(std::move(root)),
          ready_dir_(root_ / "ready"),
          queue_capacity_(queue_capacity),
          max_spool_bytes_(max_spool_bytes) {
        fs::create_directories(ready_dir_);
        remove_incomplete_directories();
        writer_ = std::thread(&DurableSpoolWriter::run, this);
    }

    ~DurableSpoolWriter() {
        stop();
    }

    bool enqueue(EventWorkItem item, std::string& error) {
        auto completion = std::make_shared<Completion>();

        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] {
            return queue_.size() < queue_capacity_ || failed_ || stopping_;
        });

        if (failed_ || stopping_) {
            error = failure_message_.empty()
                ? "spool writer is stopping"
                : failure_message_;
            return false;
        }

        queue_.push_back(PendingItem{std::move(item), completion});
        not_empty_.notify_one();

        // The streaming callback waits only for the local durable spool write,
        // never for MinIO or PostgreSQL. This makes the event durable before
        // the pipeline advances to the next buffer.
        completed_.wait(lock, [&] {
            return completion->done || failed_ || stopping_;
        });

        if (completion->done && completion->ok)
            return true;

        error = failure_message_.empty()
            ? "event was not committed to the local spool"
            : failure_message_;
        return false;
    }

    bool failed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return failed_;
    }

    std::string failure_message() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return failure_message_;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (stopping_)
                return;
            stopping_ = true;
        }

        not_empty_.notify_all();
        not_full_.notify_all();
        completed_.notify_all();

        if (writer_.joinable())
            writer_.join();
    }

private:
    void remove_incomplete_directories() {
        std::error_code ec;
        for (fs::directory_iterator it(root_, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string name = it->path().filename().string();
            if (name.rfind(".tmp_", 0) == 0) {
                std::error_code remove_error;
                fs::remove_all(it->path(), remove_error);
            }
        }
    }

    void persist(const EventWorkItem& item) {
        const auto now = std::chrono::steady_clock::now();
        if (last_size_scan_.time_since_epoch().count() == 0 ||
            now - last_size_scan_ >= std::chrono::seconds(10)) {
            const uint64_t current = directory_size(ready_dir_);
            last_size_scan_ = now;
            if (current + item.rgb.size() > max_spool_bytes_) {
                throw std::runtime_error(
                    "EVENT_SPOOL_MAX_BYTES reached; refusing to discard event " +
                    item.event_id
                );
            }
        }

        const fs::path temp_dir =
            root_ / (".tmp_" + item.event_id + "_" + std::to_string(::getpid()));
        const fs::path final_dir = ready_dir_ / item.event_id;

        if (fs::exists(final_dir))
            throw std::runtime_error("event already exists in spool: " + item.event_id);

        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directory(temp_dir);

        try {
            write_all_and_sync(
                temp_dir / "frame.rgb",
                item.rgb.data(),
                item.rgb.size()
            );
            write_all_and_sync(
                temp_dir / "event.json",
                item.event_json.data(),
                item.event_json.size()
            );
            sync_directory(temp_dir);
            fs::rename(temp_dir, final_dir);
            sync_directory(ready_dir_);
        } catch (...) {
            std::error_code cleanup_error;
            fs::remove_all(temp_dir, cleanup_error);
            throw;
        }
    }

    void run() {
        while (true) {
            PendingItem pending;

            {
                std::unique_lock<std::mutex> lock(mutex_);
                not_empty_.wait(lock, [&] {
                    return stopping_ || failed_ || !queue_.empty();
                });

                if (failed_)
                    break;

                if (queue_.empty() && stopping_)
                    break;

                pending = std::move(queue_.front());
                queue_.pop_front();
                not_full_.notify_one();
            }

            try {
                persist(pending.item);

                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    pending.completion->done = true;
                    pending.completion->ok = true;
                }
                completed_.notify_all();

                std::cout << "[EVENT_SPOOLED] "
                          << pending.item.event_id
                          << " bytes=" << pending.item.rgb.size()
                          << std::endl;
            } catch (const std::exception& exc) {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    failed_ = true;
                    failure_message_ = exc.what();
                    pending.completion->done = true;
                    pending.completion->ok = false;
                }

                std::cerr << "[SPOOL_FATAL] " << exc.what() << std::endl;
                completed_.notify_all();
                not_full_.notify_all();
                not_empty_.notify_all();
                break;
            }
        }
    }

    fs::path root_;
    fs::path ready_dir_;
    size_t queue_capacity_;
    uint64_t max_spool_bytes_;
    std::thread writer_;
    mutable std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::condition_variable completed_;
    std::deque<PendingItem> queue_;
    bool stopping_ = false;
    bool failed_ = false;
    std::string failure_message_;
    std::chrono::steady_clock::time_point last_size_scan_{};
};

struct CaptureContext {
    Options options;
    DurableSpoolWriter spool;
    EventRules event_rules;
    std::atomic<bool> ready{false};
    std::atomic<uint64_t> event_count{0};

    CaptureContext(const Options& opts, uint64_t max_spool_bytes)
        : options(opts),
          spool(opts.spool_dir, 8, max_spool_bytes) {}
};

std::string build_event_json(
    const CaptureContext& context,
    const NvDsFrameMeta* frame_meta,
    uint32_t width,
    uint32_t height,
    const std::string& event_id,
    const std::string& timestamp,
    std::string& detections_json,
    unsigned int& detection_count,
    bool& qualifying_detection
) {
    std::ostringstream detections;
    detections << std::fixed << std::setprecision(6) << "[";

    detection_count = 0;
    qualifying_detection = false;

    for (NvDsMetaList* node = frame_meta->obj_meta_list;
         node != nullptr; node = node->next) {
        const auto* object = static_cast<NvDsObjectMeta*>(node->data);
        if (!object)
            continue;

        const auto& rect = object->rect_params;
        if (!std::isfinite(rect.left) ||
            !std::isfinite(rect.top) ||
            !std::isfinite(rect.width) ||
            !std::isfinite(rect.height) ||
            !std::isfinite(object->confidence)) {
            continue;
        }

        const double x1 = std::clamp(
            static_cast<double>(rect.left) / width, 0.0, 1.0
        );
        const double y1 = std::clamp(
            static_cast<double>(rect.top) / height, 0.0, 1.0
        );
        const double x2 = std::clamp(
            static_cast<double>(rect.left + rect.width) / width, 0.0, 1.0
        );
        const double y2 = std::clamp(
            static_cast<double>(rect.top + rect.height) / height, 0.0, 1.0
        );

        if (x2 <= x1 || y2 <= y1)
            continue;

        if (detection_count > 0)
            detections << ",";

        detections << "{"
                   << "\"class_id\":" << object->class_id << ","
                   << "\"class_name\":\""
                   << json_escape(std::string(object->obj_label)) << "\","
                   << "\"confidence\":" << object->confidence << ","
                   << "\"bbox\":{"
                   << "\"x\":" << x1 << ","
                   << "\"y\":" << y1 << ","
                   << "\"width\":" << (x2 - x1) << ","
                   << "\"height\":" << (y2 - y1)
                   << "}}";

        ++detection_count;

        if (context.event_rules.qualifies(
                static_cast<int>(object->class_id),
                object->confidence)) {
            qualifying_detection = true;
        }
    }

    detections << "]";
    detections_json = detections.str();

    std::ostringstream json;
    json << "{"
         << "\"schema_version\":1,"
         << "\"event_id\":\"" << json_escape(event_id) << "\","
         << "\"camera_id\":\"" << json_escape(context.options.camera_id) << "\","
         << "\"worker_id\":\"" << json_escape(context.options.worker_id) << "\","
         << "\"source_session_id\":\""
         << json_escape(context.options.source_session_id) << "\","
         << "\"assignment_epoch\":" << context.options.assignment_epoch << ","
         << "\"config_version\":" << context.options.config_version << ","
         << "\"frame_number\":" << frame_meta->frame_num << ","
         << "\"source_id\":" << frame_meta->source_id << ","
         << "\"source_timestamp\":\"" << timestamp << "\","
         << "\"event_timestamp\":\"" << timestamp << "\","
         << "\"buffer_pts_ns\":";

    if (GST_CLOCK_TIME_IS_VALID(frame_meta->buf_pts))
        json << frame_meta->buf_pts;
    else
        json << "null";

    json << ","
         << "\"model_id\":\"" << json_escape(context.options.model_id) << "\","
         << "\"model_version\":\""
         << json_escape(context.options.model_version) << "\","
         << "\"event_type\":\"detection_event\","
         << "\"model_output\":{"
         << "\"frame_width\":" << width << ","
         << "\"frame_height\":" << height << ","
         << "\"coordinate_system\":\"normalized_0_to_1\","
         << "\"detections\":" << detections_json
         << "}}";

    return json.str();
}

GstFlowReturn on_new_sample(GstAppSink* sink, gpointer user_data) {
    auto* context = static_cast<CaptureContext*>(user_data);
    GstSample* sample = gst_app_sink_pull_sample(sink);

    if (!sample)
        return GST_FLOW_EOS;

    GstCaps* caps = gst_sample_get_caps(sample);
    GstBuffer* buffer = gst_sample_get_buffer(sample);

    if (!caps || !buffer) {
        gst_sample_unref(sample);
        return GST_FLOW_ERROR;
    }

    GstVideoInfo info;
    gst_video_info_init(&info);

    if (!gst_video_info_from_caps(&info, caps) ||
        GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_RGB) {
        std::cerr << "[CAPTURE_ERROR] Appsink must receive RGB video"
                  << std::endl;
        gst_sample_unref(sample);
        return GST_FLOW_ERROR;
    }

    NvDsBatchMeta* batch_meta = gst_buffer_get_nvds_batch_meta(buffer);
    if (!batch_meta || !batch_meta->frame_meta_list) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    // nvstreamdemux emits one source frame per output buffer. This deployment
    // currently supports one camera, so the first frame metadata belongs to
    // the RGB sample.
    auto* frame_meta = static_cast<NvDsFrameMeta*>(
        batch_meta->frame_meta_list->data
    );

    if (!frame_meta || !frame_meta->bInferDone) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    if (!context->ready.exchange(true)) {
        std::cout << "[PIPELINE_READY] Inference metadata and RGB frames received"
                  << std::endl;
    }

    const uint32_t width = GST_VIDEO_INFO_WIDTH(&info);
    const uint32_t height = GST_VIDEO_INFO_HEIGHT(&info);

    std::string detections_json;
    unsigned int detection_count = 0;
    bool qualifying_detection = false;

    const std::string timestamp = utc_timestamp();
    build_event_json(
        *context,
        frame_meta,
        width,
        height,
        "evt_pending",
        timestamp,
        detections_json,
        detection_count,
        qualifying_detection
    );

    if (detection_count == 0 ||
        !context->event_rules.should_emit(qualifying_detection)) {
        gst_sample_unref(sample);
        return GST_FLOW_OK;
    }

    GstVideoFrame video_frame;
    if (!gst_video_frame_map(&video_frame, &info, buffer, GST_MAP_READ)) {
        std::cerr << "[CAPTURE_ERROR] Could not map RGB event frame"
                  << std::endl;
        gst_sample_unref(sample);
        return GST_FLOW_ERROR;
    }

    const auto* plane = static_cast<const uint8_t*>(
        GST_VIDEO_FRAME_PLANE_DATA(&video_frame, 0)
    );
    const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&video_frame, 0);

    if (!plane || stride < static_cast<int>(width * 3U)) {
        gst_video_frame_unmap(&video_frame);
        gst_sample_unref(sample);
        std::cerr << "[CAPTURE_ERROR] Invalid RGB plane layout"
                  << std::endl;
        return GST_FLOW_ERROR;
    }

    GstFlowReturn flow_result = GST_FLOW_OK;

    try {
        gchar* uuid = g_uuid_string_random();
        if (!uuid)
            throw std::runtime_error("Could not allocate event UUID");

        const std::string stable_event_id = std::string("evt_") + uuid;
        g_free(uuid);

        std::string ignored_detections;
        unsigned int ignored_count = 0;
        bool ignored_qualifying = false;
        const std::string event_json = build_event_json(
            *context,
            frame_meta,
            width,
            height,
            stable_event_id,
            timestamp,
            ignored_detections,
            ignored_count,
            ignored_qualifying
        );

        EventWorkItem item;
        item.event_id = stable_event_id;
        item.event_json = event_json;
        item.width = width;
        item.height = height;
        item.rgb.resize(static_cast<size_t>(width) * height * 3U);

        const size_t row_bytes = static_cast<size_t>(width) * 3U;
        for (uint32_t row = 0; row < height; ++row) {
            std::memcpy(
                item.rgb.data() + static_cast<size_t>(row) * row_bytes,
                plane + static_cast<size_t>(row) * stride,
                row_bytes
            );
        }

        std::string spool_error;
        if (!context->spool.enqueue(std::move(item), spool_error)) {
            std::cerr << "[SPOOL_FATAL] " << spool_error << std::endl;
            flow_result = GST_FLOW_ERROR;
        } else {
            const uint64_t count = ++context->event_count;
            std::cout << "[EVENT_CAPTURED] "
                      << stable_event_id
                      << " frame=" << frame_meta->frame_num
                      << " detections=" << detection_count
                      << " total=" << count
                      << std::endl;
        }
    } catch (const std::exception& exc) {
        std::cerr << "[CAPTURE_ERROR] " << exc.what() << std::endl;
        flow_result = GST_FLOW_ERROR;
    } catch (...) {
        std::cerr << "[CAPTURE_ERROR] Unknown exception in appsink callback"
                  << std::endl;
        flow_result = GST_FLOW_ERROR;
    }

    gst_video_frame_unmap(&video_frame);
    gst_sample_unref(sample);
    return flow_result;
}

uint64_t env_u64(const char* name, uint64_t fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value)
        return fallback;

    try {
        size_t used = 0;
        const auto parsed = std::stoull(value, &used);
        if (used != std::strlen(value))
            throw std::invalid_argument("trailing characters");
        return parsed;
    } catch (...) {
        throw std::runtime_error(std::string("Invalid environment value: ") + name);
    }
}

Options parse_options(int argc, char** argv) {
    std::map<std::string, std::string> values;

    for (int i = 1; i < argc; ++i) {
        const std::string key(argv[i]);
        if (key == "--help") {
            std::cout
                << "event_capture_worker --rtsp-url URL --config PATH "
                << "--camera-id ID --worker-id ID --source-session-id ID "
                << "--model-id ID --model-version VERSION "
                << "--assignment-epoch N --config-version N "
                << "--width N --height N --fps N --spool-dir PATH\n";
            std::exit(0);
        }

        if (key.rfind("--", 0) != 0 || i + 1 >= argc)
            throw std::runtime_error("Invalid command-line argument: " + key);

        values[key.substr(2)] = argv[++i];
    }

    auto required = [&](const char* key) -> std::string {
        const auto it = values.find(key);
        if (it == values.end() || it->second.empty())
            throw std::runtime_error(std::string("Missing --") + key);
        return it->second;
    };

    auto number = [&](const char* key) -> uint64_t {
        const std::string text = required(key);
        size_t used = 0;
        const uint64_t value = std::stoull(text, &used);
        if (used != text.size() || value == 0)
            throw std::runtime_error(std::string("Invalid --") + key);
        return value;
    };

    Options options;
    options.rtsp_url = required("rtsp-url");
    options.infer_config = required("config");
    options.camera_id = required("camera-id");
    options.worker_id = required("worker-id");
    options.source_session_id = required("source-session-id");
    options.model_id = required("model-id");
    options.model_version = required("model-version");
    options.assignment_epoch = number("assignment-epoch");
    options.config_version = number("config-version");
    options.width = static_cast<uint32_t>(number("width"));
    options.height = static_cast<uint32_t>(number("height"));
    options.fps = static_cast<uint32_t>(number("fps"));

    const auto spool_it = values.find("spool-dir");
    options.spool_dir = spool_it == values.end()
        ? "/workspace/var/event-spool"
        : spool_it->second;

    return options;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        const uint64_t max_spool_bytes =
            env_u64("EVENT_SPOOL_MAX_BYTES",
                    10ULL * 1024ULL * 1024ULL * 1024ULL);

        std::signal(SIGINT, handle_signal);
        std::signal(SIGTERM, handle_signal);
        gst_init(&argc, &argv);

        CaptureContext context(options, max_spool_bytes);

        std::ostringstream description;
        description
            << "nvstreammux name=mux "
            << "batch-size=1 "
            << "width=" << options.width << " "
            << "height=" << options.height << " "
            << "live-source=1 "
            << "batched-push-timeout=40000 "

            << "rtspsrc name=source protocols=tcp latency=100 "
            << "! rtph264depay "
            << "! h264parse "
            << "! nvv4l2decoder "
            << "! nvvideoconvert "
            << "! video/x-raw,format=NV12 "
            << "! videorate drop-only=true "
            << "! video/x-raw,framerate=" << options.fps << "/1 "
            << "! nvvideoconvert "
            << "! video/x-raw(memory:NVMM),format=NV12 "
            << "! mux.sink_0 "

            << "mux. "
            << "! nvinferserver "
            << "config-file-path=" << options.infer_config << " "
            << "! nvstreamdemux name=demux "

            << "demux.src_0 "
            << "! queue "
            << "! nvvideoconvert "
            << "! video/x-raw,format=RGB "
            << "! appsink name=event_sink "
            << "emit-signals=true "
            << "max-buffers=4 "
            << "drop=false "
            << "sync=false";

        GError* parse_error = nullptr;
        GstElement* pipeline = gst_parse_launch(
            description.str().c_str(), &parse_error
        );

        if (!pipeline || parse_error) {
            const std::string message = parse_error
                ? parse_error->message
                : "gst_parse_launch returned null";

            if (parse_error)
                g_error_free(parse_error);
            if (pipeline)
                gst_object_unref(pipeline);

            throw std::runtime_error("Pipeline construction failed: " + message);
        }

        GstElement* source = gst_bin_get_by_name(
            GST_BIN(pipeline), "source"
        );
        GstElement* sink = gst_bin_get_by_name(
            GST_BIN(pipeline), "event_sink"
        );

        if (!source || !sink) {
            if (source)
                gst_object_unref(source);
            if (sink)
                gst_object_unref(sink);
            gst_object_unref(pipeline);
            throw std::runtime_error("Could not locate RTSP source or event appsink");
        }

        g_object_set(
            G_OBJECT(source),
            "location", options.rtsp_url.c_str(),
            nullptr
        );

        g_signal_connect(
            sink,
            "new-sample",
            G_CALLBACK(on_new_sample),
            &context
        );

        gst_object_unref(source);
        gst_object_unref(sink);

        GstBus* bus = gst_element_get_bus(pipeline);

        if (gst_element_set_state(pipeline, GST_STATE_PLAYING) ==
            GST_STATE_CHANGE_FAILURE) {
            gst_object_unref(bus);
            gst_element_set_state(pipeline, GST_STATE_NULL);
            gst_object_unref(pipeline);
            throw std::runtime_error("Could not set DeepStream pipeline to PLAYING");
        }

        const auto startup_deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(30);

        int exit_code = 0;
        bool finished = false;

        while (!stop_requested && !finished) {
            GstMessage* message = gst_bus_timed_pop_filtered(
                bus,
                500 * GST_MSECOND,
                static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS)
            );

            if (message) {
                if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
                    GError* error = nullptr;
                    gchar* debug = nullptr;
                    gst_message_parse_error(message, &error, &debug);

                    std::cerr << "[PIPELINE_ERROR] "
                              << (error ? error->message : "unknown")
                              << std::endl;

                    if (debug)
                        std::cerr << debug << std::endl;

                    if (error)
                        g_error_free(error);
                    g_free(debug);
                    exit_code = 1;
                }
                gst_message_unref(message);
                finished = true;
            }

            if (context.spool.failed()) {
                std::cerr << "[SPOOL_FATAL] "
                          << context.spool.failure_message()
                          << std::endl;
                exit_code = 1;
                finished = true;
            }

            if (!context.ready.load() &&
                std::chrono::steady_clock::now() > startup_deadline) {
                std::cerr << "[PIPELINE_ERROR] No inference frames received "
                             "within 30 seconds"
                          << std::endl;
                exit_code = 1;
                finished = true;
            }
        }

        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(bus);
        gst_object_unref(pipeline);

        // Drain the local spool writer before process exit.
        context.spool.stop();

        std::cout << "[PIPELINE_STOPPED] events_spooled="
                  << context.event_count.load() << std::endl;

        return exit_code;
    } catch (const std::exception& exc) {
        std::cerr << "[FATAL] " << exc.what() << std::endl;
        return 1;
    }
}
