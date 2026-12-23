// Tests for Buffer. Run with:  ctest --test-dir build --output-on-failure
// Read these top to bottom: they show, step by step, what owning and moving memory means.

#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>
#include "buffer.h"

static int failures = 0;

void check(bool condition, const char* description) {
    if (condition) {
        std::cout << "  ok    " << description << "\n";
    } else {
        std::cout << "  FAIL  " << description << "\n";
        ++failures;
    }
}

// Rules checked by the COMPILER. If one breaks, this file doesn't even compile.
static_assert(!std::is_copy_constructible_v<Buffer>, "Buffer must not be copyable");
static_assert(!std::is_copy_assignable_v<Buffer>, "Buffer must not be copy-assignable");
static_assert(std::is_nothrow_move_constructible_v<Buffer>, "move constructor must be noexcept");
static_assert(std::is_nothrow_move_assignable_v<Buffer>, "move assignment must be noexcept");

Buffer make_buffer(std::size_t size, float first_value) {
    Buffer b(size);
    b.data()[0] = first_value;
    return b; // moved out (or built directly in place), never copied
}

int main() {
    std::cout << "create\n";
    {
        Buffer b(4);
        check(b.size() == 4, "has the requested size");
        check(b.data() != nullptr, "owns memory");
        check(b.data()[0] == 0.0f && b.data()[3] == 0.0f, "starts filled with zeros");
        b.data()[2] = 5.0f;
        check(b.data()[2] == 5.0f, "can write and read back");

        const Buffer& read_only = b;
        check(read_only.data()[2] == 5.0f, "readable through a const reference");
    }

    std::cout << "move constructor:  Buffer b(std::move(a))\n";
    {
        Buffer a(4);
        a.data()[1] = 7.0f;
        const float* address_before = a.data(); // where the floats live in memory

        Buffer b(std::move(a));

        check(b.size() == 4 && b.data()[1] == 7.0f, "b now has a's data");
        check(b.data() == address_before, "SAME memory address: the floats were not copied");
        check(a.data() == nullptr, "a no longer owns anything");
        check(a.size() == 0, "a's size says empty too");
    }

    std::cout << "move assignment:  b = std::move(a)\n";
    {
        Buffer a(4);
        a.data()[0] = 9.0f;
        const float* address_of_a = a.data();
        Buffer b(2); // b already owns 2 floats; they must be freed during the move

        b = std::move(a);

        check(b.size() == 4 && b.data()[0] == 9.0f, "b now has a's data");
        check(b.data() == address_of_a, "SAME memory address: nothing copied");
        check(a.data() == nullptr && a.size() == 0, "a is empty");
    }

    std::cout << "self-move:  a = std::move(a)\n";
    {
        Buffer a(3);
        a.data()[0] = 1.5f;
        Buffer& same = a; // a second name for a, so the compiler doesn't warn about the silly code
        a = std::move(same);
        check(a.size() == 3 && a.data() != nullptr && a.data()[0] == 1.5f, "nothing is lost");
    }

    std::cout << "return from a function\n";
    {
        Buffer b = make_buffer(3, 2.5f);
        check(b.size() == 3 && b.data()[0] == 2.5f, "a Buffer can be returned");
    }

    std::cout << "inside a std::vector\n";
    {
        std::vector<Buffer> buffers;
        for (int i = 0; i < 10; ++i) buffers.push_back(Buffer(100)); // the vector grows and MOVES its Buffers
        check(buffers.size() == 10 && buffers[0].size() == 100, "vector can hold and grow with Buffers");
    }

    std::cout << "empty buffer\n";
    {
        Buffer b(0);
        check(b.size() == 0, "size 0 works");
    }

    std::cout << (failures == 0 ? "\nALL PASSED\n" : "\nSOME CHECKS FAILED\n");
    return failures == 0 ? 0 : 1;
}
