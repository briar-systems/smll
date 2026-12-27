[smll](../README.md) / [backend](README.md) / **philox**

# smll.backend.philox

Philox4x32-10 counter-based pseudorandom generator shared between host and SPIR-V backends

Source: [`src/backend/philox.mach`](../../../src/backend/philox.mach)

| Functions | |
| :--- | :--- |
| [`block`](#block) | compute one four-word Philox4x32-10 block from explicit 32-bit counter and key words |
| [`word`](#word) | compute one 32-bit random word for a 64-bit element index from 32-bit words |
| [`draw`](#draw) | compute one four-word Philox4x32-10 block for a 64-bit key and 64-bit block counter |
| [`element`](#element) | compute the 32-bit random word for one 64-bit logical element index |
| [`threshold`](#threshold) | convert drop probability in [0, 1) to an exclusive 32-bit unsigned integer cutoff |

---

## Functions

### block

```mach
pub fun block(c0: u32, c1: u32, c2: u32, c3: u32, k0: u32, k1: u32) [4]u32
```

compute one four-word Philox4x32-10 block from explicit 32-bit counter and key words

| Parameter | |
| :--- | :--- |
| `c0` | counter word 0 (least significant bits) |
| `c1` | counter word 1 |
| `c2` | counter word 2 |
| `c3` | counter word 3 |
| `k0` | key word 0 (least significant bits) |
| `k1` | key word 1 |
| **returns** | four pseudorandom 32-bit words |

### word

```mach
pub fun word(index_lo: u32, index_hi: u32, k0: u32, k1: u32) u32
```

compute one 32-bit random word for a 64-bit element index from 32-bit words

| Parameter | |
| :--- | :--- |
| `index_lo` | low 32 bits of the element index |
| `index_hi` | high 32 bits of the element index |
| `k0` | low 32 bits of the 64-bit key |
| `k1` | high 32 bits of the 64-bit key |
| **returns** | uniform pseudorandom word for the element |

### draw

Only where `$mach.build.arch != $mach.arch.spirv`.

```mach
pub fun draw(key: u64, block_index: u64) [4]u32
```

compute one four-word Philox4x32-10 block for a 64-bit key and 64-bit block counter

| Parameter | |
| :--- | :--- |
| `key` | 64-bit key |
| `block_index` | 64-bit block counter (index / 4) |
| **returns** | four pseudorandom 32-bit words |

### element

Only where `$mach.build.arch != $mach.arch.spirv`.

```mach
pub fun element(key: u64, index: u64) u32
```

compute the 32-bit random word for one 64-bit logical element index

| Parameter | |
| :--- | :--- |
| `key` | 64-bit key |
| `index` | 64-bit logical element index |
| **returns** | uniform pseudorandom word for index |

### threshold

Only where `$mach.build.arch != $mach.arch.spirv`.

```mach
pub fun threshold(probability: f64) u32
```

convert drop probability in [0, 1) to an exclusive 32-bit unsigned integer cutoff

| Parameter | |
| :--- | :--- |
| `probability` | drop probability in [0, 1) |
| **returns** | floor(probability * 2^32), clamped to uint32 max below one |

