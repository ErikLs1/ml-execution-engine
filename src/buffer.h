#pragma once

#include <cstddef>
#include <memory>

// ---------------------------------------------------------------------------
// Buffer: owns a block of floats on the heap.
//  - Exactly one Buffer holds the key at a time (one owner).
//  - When that Buffer dies, the house is demolished (memory freed). Automatic, thanks to unique_ptr.
//  - You can't COPY the key (that would mean two owners → freed twice → crash).
//  - You CAN HAND OVER the key (move): the new Buffer owns the house, the old one is left empty.
// ---------------------------------------------------------------------------
class Buffer {
public:
    // Allocate `size` floats on the heap, all set to 0.
    explicit Buffer(std::size_t size);

    // Destructor. unique_ptr frees the memory by itself, so we don't need to write anything.
    ~Buffer() = default;

    // No copying: two Buffers must never own the same memory.
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    // Moving = handing over the key. `Buffer&&` means "a Buffer we're allowed to take from".
    // `noexcept` = promises it never throws. std::vector needs this promise to move Buffers
    // (instead of copying them) when it grows.
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    std::size_t size() const;

    // Raw pointer to the first float, for reading/writing. The Buffer still owns the memory.
    float* data();
    const float* data() const;

private:
    std::unique_ptr<float[]> data_;
    std::size_t size_;
};
