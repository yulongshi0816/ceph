// -*- mode:C++; tab-width:8; c-basic-offset:2; indent-tabs-mode:nil -*-
// vim: ts=8 sw=2 sts=2 expandtab

#pragma once

#include <atomic>
#include <cstdint>

// Lock-free time-slot ring tracking all in-flight IOs (async AIO and sync
// read/write/flush). Each 64-bit slot packs (count:24 | oldest_tick:40)
// where 1 tick = SLOT_MS ms. When a slot is non-empty, its oldest_tick is
// preserved even across ring wraparounds until count returns to 0.
struct InflightTracker {
  static constexpr uint32_t NUM_SLOTS = 256;
  static constexpr uint64_t SLOT_MS = 100;
  static constexpr uint64_t TICK_MASK = (1ULL << 40) - 1;
  static constexpr uint64_t COUNT_UNIT = (1ULL << 40);

  std::atomic<uint64_t> slots[NUM_SLOTS]{};
  std::atomic<uint64_t> total{0};

  uint32_t begin(uint64_t now_ms) {
    uint64_t cur_tick = (now_ms / SLOT_MS) & TICK_MASK;
    uint32_t idx = static_cast<uint32_t>(cur_tick & (NUM_SLOTS - 1));
    uint64_t cur = slots[idx].load(std::memory_order_relaxed);
    for (;;) {
      uint64_t cnt = cur >> 40;
      uint64_t next = (cnt == 0)
        ? (COUNT_UNIT | cur_tick)
        : ((cnt + 1) << 40) | (cur & TICK_MASK);
      if (slots[idx].compare_exchange_weak(cur, next,
                                           std::memory_order_relaxed,
                                           std::memory_order_relaxed)) {
        break;
      }
    }
    total.fetch_add(1, std::memory_order_relaxed);
    return idx;
  }

  void end(uint32_t idx) {
    slots[idx].fetch_sub(COUNT_UNIT, std::memory_order_relaxed);
    total.fetch_sub(1, std::memory_order_relaxed);
  }

  uint64_t count() const {
    return total.load(std::memory_order_relaxed);
  }

  uint64_t oldest_age_ms(uint64_t now_ms) const {
    if (total.load(std::memory_order_relaxed) == 0) {
      return 0;
    }
    uint64_t cur_tick = (now_ms / SLOT_MS) & TICK_MASK;
    bool found = false;
    uint64_t min_tick = 0;
    for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
      uint64_t v = slots[i].load(std::memory_order_relaxed);
      if ((v >> 40) > 0) {
        uint64_t t = v & TICK_MASK;
        if (!found || t < min_tick) {
          min_tick = t;
          found = true;
        }
      }
    }
    if (!found || cur_tick <= min_tick) {
      return 0;
    }
    return (cur_tick - min_tick) * SLOT_MS;
  }
};

struct ScopedInflight {
  InflightTracker& tracker;
  uint32_t slot = 0;
  bool active;

  ScopedInflight(InflightTracker& t, uint64_t now_ms, bool active_ = true)
    : tracker(t), active(active_) {
    if (active) {
      slot = tracker.begin(now_ms);
    }
  }
  ~ScopedInflight() {
    if (active) {
      tracker.end(slot);
    }
  }
  ScopedInflight(const ScopedInflight&) = delete;
  ScopedInflight& operator=(const ScopedInflight&) = delete;
};
