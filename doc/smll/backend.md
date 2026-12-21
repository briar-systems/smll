[smll](README.md) / **backend**

# smll.backend

typed device interface. a backend owns its resources and the application selects devices explicitly

Source: [`src/backend.mach`](../../src/backend.mach)

| Type | | |
| :--- | :--- | :--- |
| [`DType`](#dtype) | `tag` | representation of tensor elements in device storage |
| [`Operation`](#operation) | `tag` | operations understood by the device dispatcher |
| [`Buffer`](#buffer) | `rec` | storage shared by every view and parameter binding |
| [`View`](#view) | `rec` | strided matrix within one allocation, with zero strides for broadcast axes |
| [`Command`](#command) | `rec` | a single matrix or elementwise dispatch |
| [`Device`](#device) | `rec` | one open device |
| [`Driver`](#driver) | `rec` | application-supplied factory, independent of the device lifetime |

| Functions | |
| :--- | :--- |
| [`sync`](#sync) | wait for all outstanding operations on a device |
| [`close`](#close) | release an idle device, refusing to invalidate live tapes |
| [`submit`](#submit) | enqueue a command only when every operand resides on the destination device |
| [`transfer`](#transfer) | copy a byte range between host memory and a device allocation |

---

## Types

### DType

```mach
pub tag DType: u8 {
    double;
    single;
}
```

representation of tensor elements in device storage

| Case | Payload | |
| :--- | :--- | :--- |
| `double` |  | binary64 |
| `single` |  | binary32 |

### Operation

```mach
pub tag Operation: u8 {
    product;
    add;
    sub;
    mul;
    div;
    relu;
    unary;
    binary;
}
```

operations understood by the device dispatcher

| Case | Payload | |
| :--- | :--- | :--- |
| `product` |  | matrix multiplication |
| `add` |  | elementwise addition |
| `sub` |  | elementwise subtraction |
| `mul` |  | elementwise multiplication |
| `div` |  | elementwise division |
| `relu` |  | rectified linear activation |
| `unary` |  | caller-provided scalar map |
| `binary` |  | caller-provided scalar zip |

### Buffer

```mach
pub rec Buffer {
    device: *Device;
    dtype:  DType;
    bytes:  usize;
    handle: ptr;
    mapped: ptr;
    next:   *Buffer;
}
```

storage shared by every view and parameter binding

| Field | Type | |
| :--- | :--- | :--- |
| `device` | `*Device` | device owning the allocation |
| `dtype` | `DType` | representation of the values |
| `bytes` | `usize` | size of the logical allocation in bytes |
| `handle` | `ptr` | opaque backend allocation |
| `mapped` | `ptr` | optional coherent host mapping |
| `next` | `*Buffer` | previous allocation on this tape |

### View

```mach
pub rec View {
    buffer: *Buffer;
    offset: usize;
    row:    usize;
    col:    usize;
}
```

strided matrix within one allocation, with zero strides for broadcast axes

| Field | Type | |
| :--- | :--- | :--- |
| `buffer` | `*Buffer` | borrowed allocation |
| `offset` | `usize` | first physical element |
| `row` | `usize` | row stride in elements |
| `col` | `usize` | column stride in elements |

### Command

```mach
pub rec Command {
    op:     Operation;
    a:      View;
    b:      View;
    y:      View;
    rows:   usize;
    cols:   usize;
    inner:  usize;
    unary:  fun(f64) f64;
    binary: fun(f64, f64) f64;
}
```

a single matrix or elementwise dispatch. backends copy any metadata needed after return

| Field | Type | |
| :--- | :--- | :--- |
| `op` | `Operation` | requested operation |
| `a` | `View` | first input |
| `b` | `View` | second input, unused by unary operations |
| `y` | `View` | dense output |
| `rows` | `usize` | output rows |
| `cols` | `usize` | output columns |
| `inner` | `usize` | contraction length for products |
| `unary` | `fun(f64) f64` | scalar rule for unary operations |
| `binary` | `fun(f64, f64) f64` | scalar rule for binary operations |

### Device

```mach
pub rec Device {
    context:     ptr;
    supports:    fun(ptr, Operation, DType) u1;
    allocate:    fun(ptr, *std.allocator.Allocator, *Buffer) u1;
    release:     fun(ptr, *Buffer);
    transfer:    fun(ptr, *Buffer, usize, ptr, usize, u1) u1;
    dispatch:    fun(ptr, *Command) u1;
    synchronize: fun(ptr) u1;
    close:       fun(ptr);
    pending:     u1;
    users:       usize;
}
```

one open device. serialize access and keep its address stable until close

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | backend-owned state |
| `supports` | `fun(ptr, Operation, DType) u1` | capability query for an operation and result precision |
| `allocate` | `fun(ptr, *std.allocator.Allocator, *Buffer) u1` | create zeroed storage using the tape allocator for metadata |
| `release` | `fun(ptr, *Buffer)` | destroy a previously allocated buffer after synchronization |
| `transfer` | `fun(ptr, *Buffer, usize, ptr, usize, u1) u1` | synchronous host transfer at a byte offset, upload when the last argument is one |
| `dispatch` | `fun(ptr, *Command) u1` | submit a validated command, retaining only its buffers |
| `synchronize` | `fun(ptr) u1` | wait for outstanding commands, nil for synchronous execution |
| `close` | `fun(ptr)` | release the device context after all tapes have detached |
| `pending` | `u1` | whether synchronization is required before host access |
| `users` | `usize` | number of tapes attached to the device |

### Driver

```mach
pub rec Driver {
    context:   ptr;
    enumerate: fun(ptr) usize;
    open:      fun(ptr, usize, *Device) u1;
}
```

application-supplied factory, independent of the device lifetime

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | borrowed configuration needed during enumeration and open |
| `enumerate` | `fun(ptr) usize` | count available adapters |
| `open` | `fun(ptr, usize, *Device) u1` | initialize one device by zero-based index and clean up partial failure |

## Functions

### sync

```mach
pub fun sync(d: *Device) u1
```

wait for all outstanding operations on a device

| Parameter | |
| :--- | :--- |
| `d` | live device |
| **returns** | one on completion, zero on device failure |

### close

```mach
pub fun close(d: *Device) u1
```

release an idle device, refusing to invalidate live tapes

| Parameter | |
| :--- | :--- |
| `d` | device opened through a driver |
| **returns** | one when released, zero if still in use or synchronization failed |

### submit

```mach
pub fun submit(c: *Command) u1
```

enqueue a command only when every operand resides on the destination device

| Parameter | |
| :--- | :--- |
| `c` | operation with validated shapes and offsets |
| **returns** | one on submission, zero for unavailable operations, foreign buffers or dispatch failure |

### transfer

```mach
pub fun transfer(buffer: *Buffer, offset: usize, host: ptr, size: usize, upload: u1) u1
```

copy a byte range between host memory and a device allocation

| Parameter | |
| :--- | :--- |
| `buffer` | live allocation |
| `offset` | first byte of the device range |
| `host` | readable source or writable destination |
| `size` | byte count |
| `upload` | one for host to device, zero for device to host |
| **returns** | one on completion, zero on invalid range or transfer failure |

