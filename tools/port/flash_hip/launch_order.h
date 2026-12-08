#pragma once

namespace starlight::flash_next::k {

bool launch_any_order_set(bool on);

struct AnyOrder {
    bool prev;
    explicit AnyOrder(bool on = true) : prev(launch_any_order_set(on)) {}
    ~AnyOrder() { launch_any_order_set(prev); }
    AnyOrder(const AnyOrder&) = delete;
    AnyOrder& operator=(const AnyOrder&) = delete;
};

}
