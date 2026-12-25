// include/strata/prefill/copy_events.hpp - which streamed expert copies get a "copied" event (#4005).
//
// The streamed prompt walk issues one host-to-device copy per expert entry on the copy stream and the compute stream
// waits for it.  By default every entry records its own event (every == 1) and the compute stream waits on the event of
// the entry it needs.  STRATA_PREFILL_COPY_EVENT_EVERY=N (tester switch) records every N-th entry only, and the
// compute stream waits on the first recorded entry at or after the one it needs: the copy stream is in order, so that
// event covers it.  The two rules are pure functions so a host test can check them without a GPU.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::prefill {

/// The value of STRATA_PREFILL_COPY_EVENT_EVERY: 1 (every entry) unless the text is a number above 1; at most 64.
inline int copy_event_every_from(int parsed) { return parsed > 1 ? (parsed < 64 ? parsed : 64) : 1; }

/// Entry `idx` of `total` records its copied event right after its copy: always with every == 1; else every N-th entry
/// and the last one.
inline bool copy_event_due(size_t idx, size_t total, int every) {
    return every <= 1 || (idx + 1) % (size_t) every == 0 || idx + 1 == total;
}

/// The entry whose recorded event a consumer waits on for entry `k`, when the entries [0, recorded) have had their
/// events decided (`recorded` = 1 + the last recorded entry) and `is_recorded(r)` says whether entry r has one.  The
/// first recorded entry at or after k; the last recorded entry (recorded - 1) when none is found, which covers k as
/// well.  Precondition: k < recorded.
template <class IsRecorded>
inline size_t copy_event_entry(size_t k, size_t recorded, IsRecorded is_recorded) {
    for (size_t r = k; r < recorded; ++r)
        if (is_recorded(r)) return r;
    return recorded - 1;
}

/// STRATA_PREFILL_COPY_WAIT_DEDUPE: the copy stream may skip its wait on the release event of entry `idx`'s slot (`rel`)
/// when the wait it made for the previous entry was on the same event (`prev_rel`).  That holds only when both slots were
/// released in the current walk (idx - 1 >= ring), because the event of an earlier walk can be re-recorded by this walk's
/// first flush, and when the ring is longer than one MMQ group of `group` experts, because a flush of a whole ring would
/// re-record the event right after the previous slot's wait.
inline bool copy_wait_dedupe_ok(size_t idx, int ring, int group, int rel, int prev_rel) {
    return ring > group && idx > (size_t) ring && rel == prev_rel;
}

/// The staged walk (a short read): which of its events and waits the two streams need.  It paid one wait, one copy and
/// one event record per expert; under WDDM each is a submission of its own, so a 2 MiB blob that crosses a PCIe 5.0
/// link in ~40 us cost ~170.  One host thread issues the copies (copy stream), launches the groups and records their
/// release events (compute stream), so both rules follow from the streams being in order:
///  - a group waits once, on the first recorded copy at or after its last one: one record per group is enough;
///  - the copy stream has waited for everything the compute stream did up to its latest wait, so a slot that was
///    released before that needs no wait of its own.
/// One object per layer; no GPU calls, so a host test can check it.  `on` false: a wait and a record per copy.
class StagedCopyEvents {
public:
    StagedCopyEvents(bool on, int slots) : on_(on), entry_(slots, -1), rel_no_(slots, -1), ev_no_(slots, -1), old_(slots, 0) {}

    /// Before slot `sl` is refilled: must the copy stream wait on release event `rel` (the event its slot was released by)?
    bool wait_release(int sl, int rel) {
        if (!on_) return true;
        const int64_t no = rel_no_[(size_t) sl];   // -1: released before this layer
        if (no < 0 ? waited_ > 0 : no <= waited_) return false;
        if (ev_no_[(size_t) rel] >= 0) { waited_ = std::max(waited_, ev_no_[(size_t) rel]); return true; }
        if (old_[(size_t) rel]) return false;      // an older layer's event, waited on already and not recorded since
        old_[(size_t) rel] = 1;
        return true;
    }
    /// Release event `rel` was just recorded on the compute stream and frees these slots.
    void released(int rel, const int* slots, int n) {
        ev_no_[(size_t) rel] = ++released_;
        for (int i = 0; i < n; ++i) rel_no_[(size_t) slots[i]] = released_;
    }
    /// Before a copy for an expert of launch group `group` is issued: the slot whose copied event must be recorded
    /// first (the last copy of the group before it), or -1.
    int record_before(size_t group) {
        const int r = on_ && !issued_.empty() && group != group_ && !issued_.back().recorded ? record_last() : -1;
        group_ = group;
        return r;
    }
    /// A copy into slot `sl` was issued.  True: record its copied event now.
    bool issued(int sl) {
        entry_[(size_t) sl] = (int64_t) issued_.size();
        issued_.push_back({sl, !on_});
        return !on_;
    }
    /// The slot whose copied event covers the copy in slot `sl`, or -1 when the compute stream has waited for a later copy
    /// already; `record`: record that event first (no later copy has one).
    int wait_copied(int sl, bool& record) {
        record = false;
        const int64_t k = entry_[(size_t) sl];
        if (on_ && k <= seen_) return -1;
        for (size_t i = (size_t) k; i < issued_.size(); ++i)
            if (issued_[i].recorded) { seen_ = (int64_t) i; return issued_[i].slot; }
        record = true;
        seen_ = (int64_t) issued_.size() - 1;
        return record_last();
    }

private:
    struct Copy { int slot; bool recorded; };
    int record_last() { issued_.back().recorded = true; return issued_.back().slot; }
    bool on_;
    std::vector<Copy> issued_;
    std::vector<int64_t> entry_;    // per slot: its latest copy
    std::vector<int64_t> rel_no_;   // per slot: the number of the release that freed it
    std::vector<int64_t> ev_no_;    // per event: the number of its latest record
    std::vector<char> old_;         // per event: waited on while it still was an earlier layer's
    int64_t released_ = 0, waited_ = 0, seen_ = -1;
    size_t group_ = 0;
};

}  // namespace strata::prefill
