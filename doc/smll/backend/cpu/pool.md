[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **pool**

# smll.backend.cpu.pool

persistent worker threads that share one job at a time with the thread that submits it

a job is published as the count of its unclaimed parts, and any thread takes a part by decrementing that count. a claim
that succeeds holds a part of the job published last, however old the count it was tried with. the submitter returns
once every part has finished, so a worker that is asleep, late or descheduled delays nothing: the threads that are
running take its share

Source: [`src/backend/cpu/pool.mach`](../../../../src/backend/cpu/pool.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Job`](#job) | `rec` | parts of one job, claimed in any order by any thread, so each part must write disjoint memory |
| [`Pool`](#pool) | `rec` | workers and the state they share |
| [`Spawn`](#spawn) | `def` | starts one thread running an entry with its argument, as thread.spawn_with does |

| Functions | |
| :--- | :--- |
| [`start`](#start) | spawn the workers of an uninitialized pool with the target's threads |
| [`start_with`](#start_with) | spawn the workers of an uninitialized pool, keeping as many as start before the first refusal |
| [`stop`](#stop) | join every worker and release the handles |
| [`size`](#size) | threads that take part in a job, counting the submitter |
| [`execute`](#execute) | run every part of a job across the workers and the calling thread, returning once all finish |

---

## Types

### Job

```mach
pub rec Job {
    context: ptr;
    run:     fun(ptr, usize, usize);
    parts:   usize;
}
```

parts of one job, claimed in any order by any thread, so each part must write disjoint memory

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | borrowed state for run |
| `run` | `fun(ptr, usize, usize)` | evaluates one part by zero-based index on the thread of the given index, zero for the submitter |
| `parts` | `usize` | number of parts, below STOPPED |

### Pool

```mach
pub rec Pool {
    alloc:    std.allocator.Allocator;
    threads:  *std.sync.thread.Thread;
    seats:    *Seat;
    capacity: usize;
    workers:  usize;
    ticket:   u32;
    pending:  u32;
    asleep:   i64;
    waiting:  i64;
    job:      Job;
}
```

workers and the state they share. keep its address stable from start to stop

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | allocator holding threads and seats |
| `threads` | `*std.sync.thread.Thread` | one handle per worker |
| `seats` | `*Seat` | one start record per worker |
| `capacity` | `usize` | length of threads and seats |
| `workers` | `usize` | spawned threads, excluding the submitting thread |
| `ticket` | `u32` | unclaimed parts of the current job, or STOPPED. idle workers sleep on it |
| `pending` | `u32` | parts of the current job yet to finish. the submitter sleeps on it |
| `asleep` | `i64` | workers sleeping on ticket |
| `waiting` | `i64` | nonzero while the submitter sleeps on pending |
| `job` | `Job` | current job, read only by a thread holding one of its parts |

### Spawn

```mach
pub def Spawn: fun(fun(*u8), *u8, *std.sync.thread.Thread) std.sync.thread.Operation
```

starts one thread running an entry with its argument, as thread.spawn_with does

## Functions

### start

```mach
pub fun start(p: *Pool, a: *std.allocator.Allocator, workers: usize) u1
```

spawn the workers of an uninitialized pool with the target's threads

| Parameter | |
| :--- | :--- |
| `p` | destination with a stable address |
| `a` | allocator for the thread handles and seats, copied into the pool |
| `workers` | threads to spawn beside the submitting thread, zero for none |
| **returns** | one on success, zero with nothing running when allocation fails |

### start_with

```mach
pub fun start_with(p: *Pool, a: *std.allocator.Allocator, workers: usize, spawn: Spawn) u1
```

spawn the workers of an uninitialized pool, keeping as many as start before the first refusal

a refused spawn is the target's answer about threads, such as a loader-hosted linux program without a
host-thread backend, so the pool runs every job with the workers it has, down to the submitter alone

| Parameter | |
| :--- | :--- |
| `p` | destination with a stable address |
| `a` | allocator for the thread handles and seats, copied into the pool |
| `workers` | threads to spawn beside the submitting thread, zero for none |
| `spawn` | starts each worker |
| **returns** | one on success, zero with nothing running when allocation fails |

### stop

```mach
pub fun stop(p: *Pool)
```

join every worker and release the handles

| Parameter | |
| :--- | :--- |
| `p` | started pool with no job running |

### size

```mach
pub fun size(p: *Pool) usize
```

threads that take part in a job, counting the submitter

| Parameter | |
| :--- | :--- |
| `p` | started pool |
| **returns** | workers plus one |

### execute

```mach
pub fun execute(p: *Pool, job: *Job)
```

run every part of a job across the workers and the calling thread, returning once all finish

| Parameter | |
| :--- | :--- |
| `p` | started pool, used by one submitter at a time |
| `job` | parts to run |

