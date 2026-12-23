[smll](../README.md) / [data](README.md) / **idx**

# smll.data.idx

IDX files, the big-endian tensor format of MNIST and Fashion-MNIST, read as datasets with positioned reads

Source: [`src/data/idx.mach`](../../../src/data/idx.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Error`](#error) | `tag` | reason an IDX pair could not be opened |
| [`Header`](#header) | `rec` | validated description of one IDX file |
| [`Source`](#source) | `rec` | one open IDX file |
| [`Idx`](#idx) | `rec` | examples pairing a features file with a targets file of equal example count |

| Functions | |
| :--- | :--- |
| [`header`](#header-1) | validate a header against the length of its file |
| [`open`](#open) | open and fully validate a features file and a targets file |
| [`dnit`](#dnit) | close both files |

---

## Types

### Error

```mach
pub tag Error: u8 {
    io: std.io.error.Error;
    magic;
    dtype: u8;
    rank;
    dims;
    size;
    count;
}
```

reason an IDX pair could not be opened

| Case | Payload | |
| :--- | :--- | :--- |
| `io` | `std.io.error.Error` | a file could not be opened, measured or read |
| `magic` |  | the first two bytes are not zero |
| `dtype` | `u8` | unknown element type code |
| `rank` |  | zero axes or more than a batch tensor holds |
| `dims` |  | a dimension is zero |
| `size` |  | the file length differs from the length the header implies, so it is truncated or has trailing bytes |
| `count` |  | the two files hold different numbers of examples |

### Header

```mach
pub rec Header {
    dtype:  u8;
    width:  usize;
    rank:   usize;
    dims:   [MAX_RANK]usize;
    offset: usize;
}
```

validated description of one IDX file

| Field | Type | |
| :--- | :--- | :--- |
| `dtype` | `u8` | element type code |
| `width` | `usize` | bytes per element |
| `rank` | `usize` | number of axes, the first counting examples |
| `dims` | `[MAX_RANK]usize` | positive size along each axis |
| `offset` | `usize` | byte position of the first element |

### Source

```mach
pub rec Source {
    file:   std.io.stream.File;
    header: Header;
    stride: usize;
}
```

one open IDX file

| Field | Type | |
| :--- | :--- | :--- |
| `file` | `std.io.stream.File` | owned read handle |
| `header` | `Header` | validated layout |
| `stride` | `usize` | bytes per example |

### Idx

```mach
pub rec Idx {
    dataset:  Dataset;
    features: Source;
    targets:  Source;
}
```

examples pairing a features file with a targets file of equal example count

| Field | Type | |
| :--- | :--- | :--- |
| `dataset` | `Dataset` | view reading examples on demand, safe across threads |
| `features` | `Source` | open features file, one example per first-axis entry |
| `targets` | `Source` | open targets file, one target per first-axis entry |

## Functions

### header

```mach
pub fun header(bytes: *u8, length: usize, file: u64) res[Header, Error]
```

validate a header against the length of its file

| Parameter | |
| :--- | :--- |
| `bytes` | the first bytes of the file |
| `length` | readable bytes, the whole file when shorter than a full header |
| `file` | total file length in bytes |
| **returns** | the header, or the first violation |

### open

```mach
pub fun open(x: *Idx, features: Path, targets: Path) err[Error]
```

open and fully validate a features file and a targets file. release with dnit

| Parameter | |
| :--- | :--- |
| `x` | destination at a stable address |
| `features` | path of the features file, such as train-images-idx3-ubyte |
| `targets` | path of the targets file, such as train-labels-idx1-ubyte |
| **returns** | the first violation with no file left open |

### dnit

```mach
pub fun dnit(x: *Idx)
```

close both files

| Parameter | |
| :--- | :--- |
| `x` | pair opened by open |

