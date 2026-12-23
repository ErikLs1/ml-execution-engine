#include "buffer.h"
#include <utility>

// Create: get memory for `size` floats from the heap.
Buffer::Buffer(std::size_t size)
    : data_(std::make_unique<float[]>(size)),
      size_(size)
{
}

// Move constructor: a NEW Buffer takes over another Buffer's memory.
Buffer::Buffer(Buffer&& other) noexcept
    : data_(std::move(other.data_)),
      size_(other.size_)
{
    other.size_ = 0;
}

// Move assignment: an EXISTING Buffer takes over another Buffer's memory.
// The difference from the move constructor: b already owns memory (its 2 floats).
// That old memory must be freed, or it leaks.
Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        data_ = std::move(other.data_);
        size_ = other.size_;
        other.size_ = 0;
    }
    return *this;
}

std::size_t Buffer::size() const {
    return size_;
}

float* Buffer::data() {
    return data_.get();
}

const float* Buffer::data() const {
    return data_.get();
}
