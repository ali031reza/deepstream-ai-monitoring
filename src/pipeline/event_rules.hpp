#pragma once

#include <chrono>

class EventRules
{
public:

    static constexpr int TRIGGER_CLASS_ID = 0;
    static constexpr double MIN_CONFIDENCE = 0.60;
    static constexpr int COOLDOWN_SECONDS = 2;

    bool qualifies(int class_id, double confidence) const
    {
        return class_id == TRIGGER_CLASS_ID
            && confidence >= MIN_CONFIDENCE;
    }

    bool should_emit(bool qualifying_detection)
    {
        if (!qualifying_detection)
            return false;

        const auto now = Clock::now();

        if (has_previous_event &&
            now - last_event <
                std::chrono::seconds(COOLDOWN_SECONDS))
        {
            return false;
        }

        last_event = now;
        has_previous_event = true;

        return true;
    }

private:

    using Clock = std::chrono::steady_clock;

    Clock::time_point last_event{};
    bool has_previous_event = false;
};
