#pragma once
#include <array>

namespace cordite {
struct Placement {
    bool peer = false, nvlink = false;
    bool display[2]{true, true};
    std::array<int, 2> free_mib{};
    // Resident-state savings relative to the measured eight-slot profile.
    std::array<int, 8> savings{};
};
Placement placement(bool tensor);
} // namespace cordite
