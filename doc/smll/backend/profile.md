[smll](../README.md) / [backend](README.md) / **profile**

# smll.backend.profile

aggregate device timing samples into per-(label, operation) rows and timeline totals

Source: [`src/backend/profile.mach`](../../../src/backend/profile.mach)

Uses types from [`smll.backend`](../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Row`](#row) | `rec` | accumulated busy time and preceding idle gaps for one (label, operation) pair |
| [`Summary`](#summary) | `rec` | timeline totals and row counts from one call to summarize |

| Functions | |
| :--- | :--- |
| [`summarize`](#summarize) | fold submission-ordered timing samples into sorted (label, operation) rows and busy/idle/span totals |

---

## Types

### Row

```mach
pub rec Row {
    label:   *u8;
    name:    *u8;
    count:   usize;
    busy_ns: u64;
    gap_ns:  u64;
}
```

accumulated busy time and preceding idle gaps for one (label, operation) pair

| Field | Type | |
| :--- | :--- | :--- |
| `label` | `*u8` | profiling label attached to the work, or "-" when unlabeled |
| `name` | `*u8` | lowercase operation name, or "transfer" for device transfers |
| `count` | `usize` | number of samples folded into this row |
| `busy_ns` | `u64` | incremental busy time added to the timeline cursor by samples in this row |
| `gap_ns` | `u64` | idle gap time immediately preceding samples in this row |

### Summary

```mach
pub rec Summary {
    count:   usize;
    omitted: usize;
    busy_ns: u64;
    idle_ns: u64;
    span_ns: u64;
    gaps:    usize;
}
```

timeline totals and row counts from one call to summarize

| Field | Type | |
| :--- | :--- | :--- |
| `count` | `usize` | number of rows written into the caller's row array |
| `omitted` | `usize` | distinct (label, operation) pairs that did not fit in the caller's row array |
| `busy_ns` | `u64` | total non-overlapping busy time across all samples |
| `idle_ns` | `u64` | total idle gap time between cursor advances |
| `span_ns` | `u64` | timeline end (busy_ns + idle_ns) |
| `gaps` | `usize` | number of positive idle gaps |

## Functions

### summarize

```mach
pub fun summarize(samples: *smll.backend.Sample, sample_count: usize, rows: *Row, capacity: usize) Summary
```

fold submission-ordered timing samples into sorted (label, operation) rows and busy/idle/span totals

each sample contributes only the portion of its interval past the running timeline cursor so overlapping
commands never double-count busy time and busy_ns + idle_ns == span_ns holds. rows are sorted descending
by busy_ns, then gap_ns, then count. distinct pairs beyond capacity are counted in Summary.omitted

| Parameter | |
| :--- | :--- |
| `samples` | submission-ordered device timing samples, or nil when sample_count is zero |
| `sample_count` | number of entries in samples |
| `rows` | caller-owned output array receiving up to capacity grouped rows, or nil for totals only |
| `capacity` | maximum number of rows to write into rows |
| **returns** | timeline totals, written row count and omitted distinct row count |

