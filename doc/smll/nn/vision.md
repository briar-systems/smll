[smll](../README.md) / [nn](README.md) / **vision**

# smll.nn.vision

padding, convolution, transposed convolution and pooling on images shaped [batch, channels, height, width]. window outputs are strided views

Source: [`src/nn/vision.mach`](../../../src/nn/vision.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Padding`](#padding) | `rec` | border around every image, in pixels |
| [`Window`](#window) | `rec` | rectangular pooling window with positive extents and steps |
| [`Placement`](#placement) | `rec` | how a filter moves over an image |
| [`Transposition`](#transposition) | `rec` | how a transposed filter spreads an image, stated as the convolution it reverses |

| Functions | |
| :--- | :--- |
| [`pad2d`](#pad2d) | surround every image with zeros |
| [`upsample2d`](#upsample2d) | enlarge images by whole factors, every pixel repeated over a block, as PyTorch's nearest interpolation does |
| [`flatten`](#flatten) | merge the channel and spatial axes into one feature axis, in channel, row, column order |
| [`conv2d`](#conv2d) | apply cross-correlation over zero-padded images, every filter reading every channel, without bias |
| [`grouped_conv2d`](#grouped_conv2d) | apply cross-correlation over zero-padded images whose channels are split into groups, without bias |
| [`biased_conv2d`](#biased_conv2d) | apply cross-correlation as grouped_conv2d does and add a bias to every output channel, in one pass where the device can |
| [`reversible`](#reversible) | whether a transposed placement has positive strides and extras within PyTorch's bound |
| [`conv_transpose2d`](#conv_transpose2d) | spread every pixel through the filters and add what overlaps, the transpose of grouped_conv2d, without bias |
| [`biased_conv_transpose2d`](#biased_conv_transpose2d) | spread every pixel as conv_transpose2d does and add a bias to every output channel, in one pass where the device can |
| [`avg_pool2d`](#avg_pool2d) | average the windows of each channel, counting the zeros of the border as PyTorch does by default |
| [`max_pool2d`](#max_pool2d) | take the maximum of the windows of each channel, splitting the gradient evenly among tied pixels |

---

## Types

### Padding

```mach
pub rec Padding {
    top:    usize;
    bottom: usize;
    left:   usize;
    right:  usize;
}
```

border around every image, in pixels

| Field | Type | |
| :--- | :--- | :--- |
| `top` | `usize` | rows added above |
| `bottom` | `usize` | rows added below |
| `left` | `usize` | columns added before the first |
| `right` | `usize` | columns added after the last |

### Window

```mach
pub rec Window {
    height:   usize;
    width:    usize;
    stride_y: usize;
    stride_x: usize;
    padding:  Padding;
    gap_y:    usize;
    gap_x:    usize;
}
```

rectangular pooling window with positive extents and steps

| Field | Type | |
| :--- | :--- | :--- |
| `height` | `usize` | rows of taps per window |
| `width` | `usize` | columns of taps per window |
| `stride_y` | `usize` | vertical step in pixels |
| `stride_x` | `usize` | horizontal step in pixels |
| `padding` | `Padding` | border the windows read around the image, at most half the height above and below and half the width beside |
| `gap_y` | `usize` | rows skipped between neighbouring rows of taps, PyTorch's dilation minus one |
| `gap_x` | `usize` | columns skipped between neighbouring columns of taps |

### Placement

```mach
pub rec Placement {
    stride_y: usize;
    stride_x: usize;
    padding:  Padding;
    gap_y:    usize;
    gap_x:    usize;
}
```

how a filter moves over an image

| Field | Type | |
| :--- | :--- | :--- |
| `stride_y` | `usize` | positive vertical step in pixels |
| `stride_x` | `usize` | positive horizontal step in pixels |
| `padding` | `Padding` | zero border the filter reads around the image |
| `gap_y` | `usize` | rows skipped between neighbouring filter rows, PyTorch's dilation minus one |
| `gap_x` | `usize` | columns skipped between neighbouring filter columns |

### Transposition

```mach
pub rec Transposition {
    placement: Placement;
    extra_y:   usize;
    extra_x:   usize;
}
```

how a transposed filter spreads an image, stated as the convolution it reverses

| Field | Type | |
| :--- | :--- | :--- |
| `placement` | `Placement` | strides, border and gaps of the reversed convolution, whose border is cropped from the result |
| `extra_y` | `usize` | rows added below the result, PyTorch's output_padding, fewer than stride_y or no more than gap_y |
| `extra_x` | `usize` | columns added after the result, fewer than stride_x or no more than gap_x |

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

### upsample2d

```mach
pub fun upsample2d(t: *Tape, x: *Tensor, rows: usize, columns: usize) *Tensor
```

enlarge images by whole factors, every pixel repeated over a block, as PyTorch's nearest interpolation does

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch shaped [batch, channels, height, width] |
| `rows` | positive number of rows each row becomes |
| `columns` | positive number of columns each column becomes |
| **returns** | image batch shaped [batch, channels, height * rows, width * columns], x itself when both factors are one, or nil on failure |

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

apply cross-correlation over zero-padded images, every filter reading every channel, without bias

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [output channels, input channels, height, width] |
| `p` | strides, zero padding and gaps between filter taps |
| **returns** | image batch with one channel per filter or nil on failure |

### grouped_conv2d

```mach
pub fun grouped_conv2d(t: *Tape, x: *Tensor, kernel: *Tensor, groups: usize, p: Placement) *Tensor
```

apply cross-correlation over zero-padded images whose channels are split into groups, without bias

the filters are split into as many runs, and each run reads only the channels of its own group. one group per
channel is a depthwise convolution

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [output channels, input channels / groups, height, width] |
| `groups` | positive number of groups, dividing both channel counts |
| `p` | strides, zero padding and gaps between filter taps |
| **returns** | image batch with one channel per filter or nil on failure |

### biased_conv2d

```mach
pub fun biased_conv2d(t: *Tape, x: *Tensor, kernel: *Tensor, bias: *Tensor, groups: usize, p: Placement) *Tensor
```

apply cross-correlation as grouped_conv2d does and add a bias to every output channel, in one pass where the device can

under autocast the bias keeps its precision and joins the sums before they round to the narrow output

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [output channels, input channels / groups, height, width] |
| `bias` | terms shaped [output channels], or nil for none |
| `groups` | positive number of groups, dividing both channel counts |
| `p` | strides, zero padding and gaps between filter taps |
| **returns** | image batch with one channel per filter or nil on failure |

### reversible

```mach
pub fun reversible(p: Transposition) u1
```

whether a transposed placement has positive strides and extras within PyTorch's bound

| Parameter | |
| :--- | :--- |
| `p` | transposed placement |
| **returns** | one when conv_transpose2d accepts it |

### conv_transpose2d

```mach
pub fun conv_transpose2d(t: *Tape, x: *Tensor, kernel: *Tensor, groups: usize, p: Transposition) *Tensor
```

spread every pixel through the filters and add what overlaps, the transpose of grouped_conv2d, without bias

each axis of n pixels grows to (n - 1) * stride + (taps - 1) * (gap + 1) + 1 + extra, less the cropped border,
which without extras is the smallest image whose convolution under the same placement has the shape of x

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [input channels, output channels / groups, height, width] |
| `groups` | positive number of groups, dividing the input channels |
| `p` | placement of the reversed convolution and the rows and columns added beyond it |
| **returns** | image batch with kernel.dims[1] times groups channels, a view on devices that crop a stored border, or nil on failure |

### biased_conv_transpose2d

```mach
pub fun biased_conv_transpose2d(t: *Tape, x: *Tensor, kernel: *Tensor, bias: *Tensor, groups: usize, p: Transposition) *Tensor
```

spread every pixel as conv_transpose2d does and add a bias to every output channel, in one pass where the device can

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `kernel` | filters shaped [input channels, output channels / groups, height, width] |
| `bias` | terms shaped [output channels], or nil for none |
| `groups` | positive number of groups, dividing the input channels |
| `p` | placement of the reversed convolution and the rows and columns added beyond it |
| **returns** | image batch as conv_transpose2d gives it, or nil on failure |

### avg_pool2d

```mach
pub fun avg_pool2d(t: *Tape, x: *Tensor, w: Window) *Tensor
```

average the windows of each channel, counting the zeros of the border as PyTorch does by default

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `w` | window dimensions, strides, zero border and gaps |
| **returns** | pooled image batch or nil on failure |

### max_pool2d

```mach
pub fun max_pool2d(t: *Tape, x: *Tensor, w: Window) *Tensor
```

take the maximum of the windows of each channel, splitting the gradient evenly among tied pixels

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input image batch |
| `w` | window dimensions, strides, gaps and a border that never wins, as PyTorch pads with negative infinity |
| **returns** | pooled image batch or nil on failure |

