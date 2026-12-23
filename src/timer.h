#pragma once

#include <chrono>
#include <string>

class Timer {
public:
    // Constructor: runs when a Timer is created. Stores the name and the start time.
    explicit Timer(std::string name);

    // Destructor: runs automatically when the Timer goes out of scope.
    ~Timer();

    // How many milliseconds since the Timer was created. Doesn't stop the timer.
    double elapsed_ms() const;

    // No copying. A copy would print a second time when IT is destroyed.
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;

private:
    using Clock = std::chrono::steady_clock; // a clock that never jumps backwards

    std::string name_;        // trailing `_` = a member variable (a common naming convention)
    Clock::time_point start_; // the moment the Timer was created
};
