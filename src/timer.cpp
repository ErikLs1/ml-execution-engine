#include <iostream>
#include "timer.h"

Timer::Timer(std::string name)
    : name_(name),
      start_(Clock::now())
{
}

Timer::~Timer() {
    std::cout << name_ << ": " << elapsed_ms() << " ms\n";
}


double Timer::elapsed_ms() const {
    auto elapsed = Clock::now() - start_;
    return  std::chrono::duration<double, std::milli>(elapsed).count();
}
