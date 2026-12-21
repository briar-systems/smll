[smll](README.md) / **vision**

# smll.vision

valid spatial windows on images shaped [batch, channels, height, width]. outputs are strided views

Source: [`src/vision.mach`](../../src/vision.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Window`](#window) | `rec` | unpadded rectangular window with positive extents and steps |

| Functions | |
| :--- | :--- |
| [`conv2d`](#conv2d) | apply cross-correlation without padding or bias |
| [`avg_pool2d`](#avg_pool2d) | average complete windows independently for each channel |

---

## Types

### Window

```mach
pub rec Window {
    height:   usize;
    width:    usize;
    stride_y: usize;
    stride_x: usize;
}
```

unpadded rectangular window with positive extents and steps

| Field | Type | |
| :--- | :--- | :--- |
| `height` | `usize` | rows per window |
| `width` | `usize` | columns per window |
| `stride_y` | `usize` | vertical step in pixels |
| `stride_x` | `usize` | horizontal step in pixels |

## Functions

### conv2d

```mach
pub fun conv2d(t: *Tape, x: *Tensor, kernel: *Tensor, stride_y: usize, stride_x: usize) *Tensor
```

apply cross-correlation without padding or bias

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [output channels, input channels, height, width] |
| `stride_y` | positive vertical step |
| `stride_x` | positive horizontal step |
| **returns** | image batch with one channel per filter or nil on failure |

### avg_pool2d

```mach
pub fun avg_pool2d(t: *Tape, x: *Tensor, w: Window) *Tensor
```

average complete windows independently for each channel

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `w` | window dimensions and strides |
| **returns** | pooled image batch or nil on failure |

