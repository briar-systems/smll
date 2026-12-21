[smll](README.md) / **vision**

# smll.vision

zero padding, convolution and pooling on images shaped [batch, channels, height, width]. window outputs are strided views

Source: [`src/vision.mach`](../../src/vision.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Window`](#window) | `rec` | unpadded rectangular window with positive extents and steps |
| [`Padding`](#padding) | `rec` | zero border around every image, in pixels |
| [`Placement`](#placement) | `rec` | how a filter moves over an image |

| Functions | |
| :--- | :--- |
| [`pad2d`](#pad2d) | surround every image with zeros |
| [`flatten`](#flatten) | merge the channel and spatial axes into one feature axis, in channel, row, column order |
| [`conv2d`](#conv2d) | apply cross-correlation over zero-padded images, without bias |
| [`avg_pool2d`](#avg_pool2d) | average complete windows independently for each channel |
| [`max_pool2d`](#max_pool2d) | take the maximum of complete windows independently for each channel, splitting the gradient evenly among tied pixels |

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

### Padding

```mach
pub rec Padding {
    top:    usize;
    bottom: usize;
    left:   usize;
    right:  usize;
}
```

zero border around every image, in pixels

| Field | Type | |
| :--- | :--- | :--- |
| `top` | `usize` | rows added above |
| `bottom` | `usize` | rows added below |
| `left` | `usize` | columns added before the first |
| `right` | `usize` | columns added after the last |

### Placement

```mach
pub rec Placement {
    stride_y: usize;
    stride_x: usize;
    padding:  Padding;
}
```

how a filter moves over an image

| Field | Type | |
| :--- | :--- | :--- |
| `stride_y` | `usize` | positive vertical step in pixels |
| `stride_x` | `usize` | positive horizontal step in pixels |
| `padding` | `Padding` | zero border the filter reads around the image |

## Functions

### pad2d

```mach
pub fun pad2d(t: *Tape, x: *Tensor, p: Padding) *Tensor
```

surround every image with zeros

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `p` | border widths |
| **returns** | dense image batch grown by the border, x itself when every width is zero, or nil on failure |

### flatten

```mach
pub fun flatten(t: *Tape, x: *Tensor) *Tensor
```

merge the channel and spatial axes into one feature axis, in channel, row, column order

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input of rank one or more whose first axis is the batch |
| **returns** | matrix shaped [batch, features], a view of dense inputs and a copy of other views, or nil on failure |

### conv2d

```mach
pub fun conv2d(t: *Tape, x: *Tensor, kernel: *Tensor, p: Placement) *Tensor
```

apply cross-correlation over zero-padded images, without bias

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [output channels, input channels, height, width] |
| `p` | strides and zero padding |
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

### max_pool2d

```mach
pub fun max_pool2d(t: *Tape, x: *Tensor, w: Window) *Tensor
```

take the maximum of complete windows independently for each channel, splitting the gradient evenly among tied pixels

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `w` | window dimensions and strides |
| **returns** | pooled image batch or nil on failure |

