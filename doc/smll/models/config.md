[smll](../README.md) / [models](README.md) / **config**

# smll.models.config

shared readers for Hugging Face model configurations. each model decides which fields it supports

Source: [`src/models/config.mach`](../../../src/models/config.mach)

| Functions | |
| :--- | :--- |
| [`load`](#load) | read one object and keep its input and parsed values alive through decode |
| [`member`](#member) | borrow a configuration field |
| [`whole`](#whole) | read a nonnegative integer |
| [`count`](#count) | read a nonnegative integer field |
| [`real`](#real) | read a numeric field |
| [`present`](#present) | whether a field holds anything |
| [`enabled`](#enabled) | whether a switch is on |
| [`disabled`](#disabled) | whether a switch that defaults to off is off |
| [`equals`](#equals) | whether a field is one string |
| [`accepts`](#accepts) | check a setting for which the model implements only its default |

---

## Functions

### load

```mach
pub fun load[C](a: *std.allocator.Allocator, path: Path, out: *C, decode: fun(*json.lib.json.Value, *C) u1) u1
```

read one object and keep its input and parsed values alive through decode

| Parameter | |
| :--- | :--- |
| `[C]` | type filled by the model |
| `a` | allocator for temporary data |
| `path` | configuration file |
| `out` | destination owned by the caller |
| `decode` | reads the object without retaining any JSON pointers |
| **returns** | one when the file is a JSON object and the model accepts it |

### member

```mach
pub fun member(root: *json.lib.json.Value, key: *u8) *json.lib.json.Value
```

borrow a configuration field

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| **returns** | value or nil if absent |

### whole

```mach
pub fun whole(v: *json.lib.json.Value, out: *usize) u1
```

read a nonnegative integer

| Parameter | |
| :--- | :--- |
| `v` | JSON value or nil |
| `out` | destination |
| **returns** | one on success |

### count

```mach
pub fun count(root: *json.lib.json.Value, key: *u8, out: *usize) u1
```

read a nonnegative integer field

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| `out` | destination |
| **returns** | one on success |

### real

```mach
pub fun real(root: *json.lib.json.Value, key: *u8, out: *f64) u1
```

read a numeric field

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| `out` | destination |
| **returns** | one on success |

### present

```mach
pub fun present(root: *json.lib.json.Value, key: *u8) u1
```

whether a field holds anything

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| **returns** | one unless the field is absent or null |

### enabled

```mach
pub fun enabled(root: *json.lib.json.Value, key: *u8) u1
```

whether a switch is on

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| **returns** | one when the field is true, zero for anything else |

### disabled

```mach
pub fun disabled(root: *json.lib.json.Value, key: *u8) u1
```

whether a switch that defaults to off is off

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| **returns** | one when the field is absent, null or false |

### equals

```mach
pub fun equals(root: *json.lib.json.Value, key: *u8, expected: *u8) u1
```

whether a field is one string

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| `expected` | string to compare with |
| **returns** | one when present and equal to expected |

### accepts

```mach
pub fun accepts(root: *json.lib.json.Value, key: *u8, expected: *u8) u1
```

check a setting for which the model implements only its default

| Parameter | |
| :--- | :--- |
| `root` | configuration object |
| `key` | field name |
| `expected` | accepted string |
| **returns** | one when absent or equal to expected |

