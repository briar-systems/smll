[smll_be_vk](README.md) / **region**

# smll_be_vk.region

free space of one memory block, kept as address-ordered runs that merge as regions return

Source: [`src/region.mach`](../../src/region.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Span`](#span) | `rec` | one run of free bytes |
| [`Space`](#space) | `rec` | the free bytes of one block |

| Functions | |
| :--- | :--- |
| [`init`](#init) | start a block of size bytes with all of it free |
| [`dnit`](#dnit) | release the run list |
| [`vacant`](#vacant) | whether no region is held, so the block is one free run |
| [`take`](#take) | take the lowest free region of size bytes whose offset is a multiple of alignment |
| [`give`](#give) | give back a region, merging it with the free runs it touches |

---

## Types

### Span

```mach
pub rec Span {
    offset: usize;
    size:   usize;
}
```

one run of free bytes

| Field | Type | |
| :--- | :--- | :--- |
| `offset` | `usize` | first byte of the run |
| `size` | `usize` | bytes in the run |

### Space

```mach
pub rec Space {
    spans: Vector[Span];
    size:  usize;
    held:  usize;
}
```

the free bytes of one block

| Field | Type | |
| :--- | :--- | :--- |
| `spans` | `Vector[Span]` | free runs in address order, no two touching |
| `size` | `usize` | bytes of the block |
| `held` | `usize` | regions taken and not given back |

## Functions

### init

```mach
pub fun init(s: *Space, a: *std.allocator.Allocator, size: usize) u1
```

start a block of size bytes with all of it free

| Parameter | |
| :--- | :--- |
| `s` | space to start, released by dnit whatever the result |
| `a` | allocator of the run list, outliving the space |
| `size` | bytes of the block, at least one |
| **returns** | whether the run list could be allocated |

### dnit

```mach
pub fun dnit(s: *Space)
```

release the run list

| Parameter | |
| :--- | :--- |
| `s` | space no region will be taken from or given to again |

### vacant

```mach
pub fun vacant(s: *Space) u1
```

whether no region is held, so the block is one free run

| Parameter | |
| :--- | :--- |
| `s` | space to ask |
| **returns** | whether every byte is free |

### take

```mach
pub fun take(s: *Space, size: usize, alignment: usize) opt[usize]
```

take the lowest free region of size bytes whose offset is a multiple of alignment

| Parameter | |
| :--- | :--- |
| `s` | space to take from |
| `size` | bytes wanted, at least one |
| `alignment` | power of two the offset is a multiple of |
| **returns** | offset of the region, none when no free run holds it or the run list cannot grow |

### give

```mach
pub fun give(s: *Space, offset: usize, size: usize)
```

give back a region, merging it with the free runs it touches

| Parameter | |
| :--- | :--- |
| `s` | space the region was taken from |
| `offset` | offset take returned |
| `size` | bytes that were taken |

