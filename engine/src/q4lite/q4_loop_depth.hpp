#pragma once

namespace strata::q4lite {

// A zero request leaves the depth unspecified and selects the loaded default.
constexpr int resolve_loop_depth(int loaded, bool dynamic, int requested) {
    const int maximum = loaded >= 2 ? loaded : 1;
    if (requested == 0) return maximum;
    if (requested == 1 || requested == maximum) return requested;
    if (dynamic && requested > 1 && requested < maximum) return requested;
    return 0;
}

}  // namespace strata::q4lite
