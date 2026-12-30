[smll](README.md) / **backend**

# smll.backend

typed device interface. a backend owns its resources and the application selects devices explicitly

Source: [`src/backend.mach`](../../src/backend.mach)

| Type | | |
| :--- | :--- | :--- |
| [`DType`](#dtype) | `tag` | representation of tensor elements in device storage |
| [`Operation`](#operation) | `tag` | operations understood by the device dispatcher |
| [`Query`](#query) | `rec` | precision of every operand slot one exact command carries, absent where the command has no such operand |
| [`Attention`](#attention) | `rec` | what one attention asks of a device besides precisions |
| [`Buffer`](#buffer) | `rec` | storage shared by every view and parameter binding |
| [`View`](#view) | `rec` | strided addressing of one operand over the output coordinates |
| [`Window`](#window) | `rec` | offsets between successive copies of a sliding window, in elements |
| [`Convolution`](#convolution) | `rec` | how filters meet images in the three convolution commands, which share this one relation |
| [`Softmax`](#softmax) | `rec` | how a softmax reads a row of scores: element k has probability exp(scale * a[k] + b[k]) over the sum of these |
| [`Adam`](#adam) | `rec` | fused Adam/AdamW step parameters |
| [`Pointwise`](#pointwise) | `tag` | elementwise operations that carry no extra payload beyond Command's views, alpha and beta |
| [`Adaptive`](#adaptive) | `rec` | parameters of an adaptive update, a / (sqrt(b) + epsilon) |
| [`Contraction`](#contraction) | `tag` | inner-product contractions along Command.inner |
| [`Reduction`](#reduction) | `tag` | reductions along Command.inner |
| [`Indexed`](#indexed) | `tag` | indexed row operations |
| [`NormKind`](#normkind) | `tag` | kind of row normalization |
| [`Norm`](#norm) | `rec` | parameters of a row normalization command |
| [`Entropy`](#entropy) | `tag` | sparse cross-entropy row operations |
| [`ConvolveTarget`](#convolvetarget) | `tag` | which operand a convolution command writes |
| [`Convolve`](#convolve) | `rec` | parameters of a convolution command |
| [`PoolTarget`](#pooltarget) | `tag` | which operand a pooling command writes |
| [`Pool`](#pool) | `rec` | parameters of a pooling command |
| [`Access`](#access) | `tag` | how a custom kernel accesses one bound buffer |
| [`Binding`](#binding) | `rec` | one whole-buffer binding at byte offset zero for a custom kernel |
| [`Kernel`](#kernel) | `rec` | backend-compiled custom compute kernel owned by its caller |
| [`Custom`](#custom) | `rec` | payload for dispatching a backend-defined custom compute kernel |
| [`Rotate`](#rotate) | `rec` | rotation direction for paired rotary turns |
| [`Sdpa`](#sdpa) | `rec` | scaled dot-product attention over 4-D operands: queries a [batch, heads, rows, depth], keys b [batch, kv, keys, depth], read-only values more[0] [batch, kv, keys, value_depth], optional additive score bias broadcast over [batch, heads, rows, keys], output y [batch, heads, rows, value_depth] matching dims and inner = keys >= 1, and optional natural log-sum-exp output more[1] [batch, heads, rows, 1] written without alpha or beta |
| [`SdpaGrad`](#sdpagrad) | `rec` | gradients of scaled dot-product attention into optional destinations dQ (y), dK (dk), and dV (dv) |
| [`Dropout`](#dropout) | `rec` | deterministic Philox4x32-10 dropout mask over logical row-major coordinates |
| [`Kind`](#kind) | `tag` | structured command family holding every operation-specific payload by value |
| [`Command`](#command) | `rec` | one dispatch over a rank-four output space: y = alpha * (op(a, b) + bias) + beta * y |
| [`Memory`](#memory) | `rec` | device buffer capacity in bytes, including size class rounding |
| [`Work`](#work) | `rec` | one submitted command recorded by the profiler |
| [`Timed`](#timed) | `tag` | what a sample timed |
| [`Sample`](#sample) | `rec` | one device timing record written into the caller's sample array by Profiler.stop |
| [`Profiler`](#profiler) | `rec` | optional hooks for asynchronous device timing, all nil on a device that cannot time its work |
| [`Device`](#device) | `rec` | one open device |
| [`Driver`](#driver) | `rec` | application-supplied factory, independent of the device lifetime |

| Functions | |
| :--- | :--- |
| [`activation_gradient`](#activation_gradient) | identify activation kernels that read an incoming gradient as their second operand |
| [`convolution`](#convolution-1) | identify the commands that relate an image, a filter bank and an output |
| [`pooling`](#pooling) | identify the commands that take the greatest pixel of windows, and its gradient |
| [`floating_only`](#floating_only) | whether a kernel requires floating-point storage for its output |
| [`extra_views`](#extra_views) | number of extra views in Command.more used by an operation (inputs or outputs) |
| [`writes_more`](#writes_more) | whether extra view slot in Command.more is written by an operation |
| [`extra_outputs`](#extra_outputs) | number of extra output views in Command.more used by an operation |
| [`wrote`](#wrote) | note that the values of an allocation may change |
| [`image_dims`](#image_dims) | shape of the image a convolution relates |
| [`filter_dims`](#filter_dims) | shape of the filter bank a convolution relates |
| [`output_dims`](#output_dims) | shape of the output a convolution relates |
| [`reset_peaks`](#reset_peaks) | begin a new measurement window without changing the buffers |
| [`size`](#size) | bytes per element of a representation |
| [`real`](#real) | whether a representation holds real numbers |
| [`accumulation`](#accumulation) | precision for persistent gradients, master weights and optimizer arithmetic |
| [`load`](#load) | decode one element of host-visible storage |
| [`store`](#store) | encode one element of host-visible storage, rounding to the representation |
| [`recode`](#recode) | convert aligned elements from one representation to another, rounding as store does |
| [`operation`](#operation-1) | flat Operation tag corresponding to a command's structured kind |
| [`operation_name`](#operation_name) | static lowercase name of an operation |
| [`command`](#command-1) | a command for one structured kind with unit scale that overwrites its output |
| [`same`](#same) | whether two element types are one |
| [`query`](#query-1) | exact query describing one command |
| [`supports`](#supports) | whether a device runs one exact command described by a query |
| [`convolves`](#convolves) | whether a device runs all three convolution commands with outputs of a precision |
| [`pools`](#pools) | whether a device runs both pooling commands with outputs of precision y and inputs of precision a |
| [`count`](#count) | number of output elements a command addresses |
| [`sync`](#sync) | wait for all outstanding operations on a device |
| [`attach`](#attach) | attach one caller to a device that can close |
| [`detach`](#detach) | detach one caller from a device that can close |
| [`close`](#close) | release an idle device, refusing to invalidate live attachments |
| [`release_kernel`](#release_kernel) | waits for queued work on the kernel's device, destroys backend state, detaches, and zeroes k |
| [`profile_start`](#profile_start) | start timing work submitted on d into a caller-owned sample array |
| [`profile_label`](#profile_label) | set the label attached to subsequently submitted commands and transfers |
| [`profile_current`](#profile_current) | current profiling label set on d, or nil when none is set |
| [`profile_stop`](#profile_stop) | synchronize d, fill recorded samples, forget the array and report how many items were seen |
| [`tap`](#tap) | expand a window command into the copy for one tap |
| [`submit`](#submit) | enqueue a command only when every operand resides on the destination device |
| [`transfer`](#transfer) | copy a byte range between host memory and a device allocation in submission order |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `RANK` | `usize` | `4` | axes in one command |
| `MORE` | `usize` | `3` | extra output views beyond y in one multi-output command, fixed per operation (see extra_outputs) |

## Types

### DType

```mach
pub tag DType: u8 {
    double;
    single;
    half;
    bfloat;
    int32;
    int8;
    uint8;
}
```

representation of tensor elements in device storage

converting a floating-point value to an integer truncates toward zero, clamps to the type's range (for example, 300
becomes 255 and -1 becomes 0 in uint8), and maps NaN to 0 on every target. callers that want rounding must round first

| Case | Payload | |
| :--- | :--- | :--- |
| `double` |  | binary64 |
| `single` |  | binary32 |
| `half` |  | binary16 |
| `bfloat` |  | upper half of a binary32, rounded to nearest even |
| `int32` |  | two's complement 32-bit integer, used for indices |
| `int8` |  | two's complement 8-bit integer, used for storage |
| `uint8` |  | unsigned 8-bit integer, used for storage |

### Operation

```mach
pub tag Operation: u8 {
    fill;
    copy;
    add;
    sub;
    mul;
    div;
    relu;
    step;
    sigmoid;
    tanh;
    exp;
    log;
    sqrt;
    product;
    sum;
    maximum;
    gather;
    scatter;
    unary;
    binary;
    weight;
    silu;
    gelu;
    erf;
    gelu_erf;
    silu_grad;
    gelu_grad;
    erf_grad;
    gelu_erf_grad;
    rms;
    layer;
    entropy;
    entropy_grad;
    windows;
    adaptive;
    q4;
    q4_min;
    q8;
    conv_output;
    conv_image;
    conv_filter;
    affine;
    rotate;
    softmax;
    softmax_grad;
    pool_max;
    pool_max_grad;
    adam;
    dropout;
    sdpa;
    sdpa_grad;
    argmax;
    topk;
    custom;
}
```

operations understood by the device dispatcher. a and b address elements at each output coordinate

| Case | Payload | |
| :--- | :--- | :--- |
| `fill` |  | every output element is alpha, no inputs are read |
| `copy` |  | a, converting between precisions |
| `add` |  | a + b |
| `sub` |  | a - b |
| `mul` |  | a * b |
| `div` |  | a / b |
| `relu` |  | max(a, 0) |
| `step` |  | one where a is positive, otherwise zero |
| `sigmoid` |  | logistic function of a |
| `tanh` |  | hyperbolic tangent of a |
| `exp` |  | natural exponential of a |
| `log` |  | natural logarithm of a |
| `sqrt` |  | square root of a |
| `product` |  | sum over k of a[k] * b[k] along the inner axis |
| `sum` |  | sum over k of a[k] along the inner axis |
| `maximum` |  | maximum over k of a[k] along the inner axis |
| `gather` |  | a at row b, where b holds int32 row numbers and a.step is the row stride |
| `scatter` |  | segmented row sums described by an int32 plan in b, see Command |
| `unary` |  | caller-provided scalar map of a, host backends only |
| `binary` |  | caller-provided scalar zip of a and b, host backends only |
| `weight` |  | zero when b is zero, otherwise a * b. suppresses non-finite masked values |
| `silu` |  | sigmoid linear unit |
| `gelu` |  | Gaussian error linear unit with the tanh approximation |
| `erf` |  | Gaussian error function |
| `gelu_erf` |  | Gaussian error linear unit with the error function |
| `silu_grad` |  | incoming gradient times the slope of silu at the first operand |
| `gelu_grad` |  | incoming gradient times the slope of gelu at the first operand |
| `erf_grad` |  | incoming gradient times the slope of erf at the first operand |
| `gelu_erf_grad` |  | incoming gradient times the slope of gelu_erf at the first operand |
| `rms` |  | root mean square normalization with gain |
| `layer` |  | centered layer normalization with gain |
| `entropy` |  | sparse negative log likelihood from logits |
| `entropy_grad` |  | softmax minus the target indicator |
| `windows` |  | ordered copies for each filter tap, independent across channels and images |
| `adaptive` |  | a / (sqrt(b) + epsilon), with the usual output blend |
| `q4` |  | product with packed four-bit weight rows in b |
| `q4_min` |  | product with packed asymmetric four-bit (scale and min) weight rows in b |
| `q8` |  | product with packed eight-bit weight rows in b |
| `conv_output` |  | output channels from an image in a and filters in b, see Convolution |
| `conv_image` |  | gradient of the image, or transposed convolution, from an output in a and filters in b |
| `conv_filter` |  | gradient of the filters from an image in a and an output in b |
| `affine` |  | a * b + b', where b' is the element b.step after b, so one operand holds a scale and a shift |
| `rotate` |  | paired rotary turn of (a, a') by (b, b'), where the second element of each pair is step elements after the first |
| `softmax` |  | probabilities of a row of scores, see Softmax |
| `softmax_grad` |  | a * (b - sum of a * b along the row), the gradient of scores with probabilities a from a gradient b |
| `pool_max` |  | greatest pixel of every window over an image in a, see Convolution |
| `pool_max_grad` |  | gradient of the image in a from a gradient b of its greatest pixels |
| `adam` |  | fused Adam/AdamW update over y, m (more[0]) and v (more[1]), or overflow check into more[2] |
| `dropout` |  | deterministic Philox4x32-10 dropout over a: zero when word \< threshold, else a, with alpha/beta blend |
| `sdpa` |  | scaled dot-product attention over queries a, keys b, values more[0], optional score bias, and optional lse more[1] |
| `sdpa_grad` |  | gradients of scaled dot-product attention into optional dQ (y), dK (kind.sdpa_grad.dk), and dV (kind.sdpa_grad.dv) |
| `argmax` |  | greatest element and its index along the inner axis of a, ignoring alpha, beta, b and bias |
| `topk` |  | top k = dims[3] descending (value, index) pairs along the inner axis of a, ignoring alpha, beta, b and bias |
| `custom` |  | backend-defined compute kernel dispatch carrying its own ordered buffer bindings and parameters |

### Query

```mach
pub rec Query {
    op:   Operation;
    y:    opt[DType];
    a:    opt[DType];
    b:    opt[DType];
    bias: opt[DType];
    more: [MORE]opt[DType];
    sdpa: Attention;
    topk: usize;
}
```

precision of every operand slot one exact command carries, absent where the command has no such operand.
a slot left out (none) means the command carries no buffer there, not that the caller does not care

| Field | Type | |
| :--- | :--- | :--- |
| `op` | `Operation` | requested operation |
| `y` | `opt[DType]` | output precision |
| `a` | `opt[DType]` | first input precision |
| `b` | `opt[DType]` | second input precision |
| `bias` | `opt[DType]` | bias precision |
| `more` | `[MORE]opt[DType]` | extra view precisions beyond y, a and b (see extra_views) |
| `sdpa` | `Attention` | extents and layout of an attention, all zero for every other operation |
| `topk` | `usize` | requested rank count k in 1..=0x80000000 for topk, zero for every other operation |

### Attention

```mach
pub rec Attention {
    batch:  usize;
    heads:  usize;
    group:  usize;
    rows:   usize;
    keys:   usize;
    depth:  usize;
    width:  usize;
    dense:  u1;
    apart:  u1;
    dk:     opt[DType];
    dv:     opt[DType];
    lse:    opt[DType];
    starts: opt[DType];
}
```

what one attention asks of a device besides precisions. a fused kernel suits only some extents, and a device refuses
those that separate commands run sooner

| Field | Type | |
| :--- | :--- | :--- |
| `batch` | `usize` | independent sequences |
| `heads` | `usize` | query heads of each |
| `group` | `usize` | query heads per key/value head |
| `rows` | `usize` | query rows |
| `keys` | `usize` | keys and values of one head |
| `depth` | `usize` | elements of one query or key |
| `width` | `usize` | elements of one value |
| `dense` | `u1` | the last axis of every operand lies side by side |
| `apart` | `u1` | no operand shares a buffer with any written output |
| `dk` | `opt[DType]` | optional gradient of keys precision (sdpa_grad only) |
| `dv` | `opt[DType]` | optional gradient of values precision (sdpa_grad only) |
| `lse` | `opt[DType]` | natural log-sum-exp precision (required for sdpa_grad) |
| `starts` | `opt[DType]` | int32 document starts for packed causal attention, none for ordinary attention |

### Buffer

```mach
pub rec Buffer {
    device: *Device;
    dtype:  DType;
    bytes:  usize;
    handle: ptr;
    mapped: ptr;
    writes: u64;
}
```

storage shared by every view and parameter binding

| Field | Type | |
| :--- | :--- | :--- |
| `device` | `*Device` | device owning the allocation |
| `dtype` | `DType` | representation of the values |
| `bytes` | `usize` | size of the logical allocation in bytes |
| `handle` | `ptr` | opaque backend allocation |
| `mapped` | `ptr` | optional coherent host mapping, nil when only transfer reaches the values |
| `writes` | `u64` | number of times the values may have changed, whichever view or binding they changed through |

### View

```mach
pub rec View {
    buffer:  *Buffer;
    offset:  usize;
    strides: [RANK]usize;
    step:    usize;
}
```

strided addressing of one operand over the output coordinates

| Field | Type | |
| :--- | :--- | :--- |
| `buffer` | `*Buffer` | borrowed allocation |
| `offset` | `usize` | first physical element |
| `strides` | `[RANK]usize` | element distance per output axis, zero to broadcast |
| `step` | `usize` | element distance along the inner axis of products, reductions and indexed operations, from scale to shift in the second operand of affine, and from the first element of a pair to the second in rotate |

### Window

```mach
pub rec Window {
    height: usize;
    width:  usize;
    ay:     usize;
    ax:     usize;
    yy:     usize;
    yx:     usize;
}
```

offsets between successive copies of a sliding window, in elements

| Field | Type | |
| :--- | :--- | :--- |
| `height` | `usize` | filter rows |
| `width` | `usize` | filter columns |
| `ay` | `usize` | input row advance |
| `ax` | `usize` | input column advance |
| `yy` | `usize` | output row advance |
| `yx` | `usize` | output column advance |

### Convolution

```mach
pub rec Convolution {
    batch:    usize;
    groups:   usize;
    inputs:   usize;
    outputs:  usize;
    height:   usize;
    width:    usize;
    taps_y:   usize;
    taps_x:   usize;
    rows:     usize;
    cols:     usize;
    stride_y: usize;
    stride_x: usize;
    pitch_y:  usize;
    pitch_x:  usize;
    top:      usize;
    left:     usize;
}
```

how filters meet images in the three convolution commands, which share this one relation

the three operands always have these shapes, whichever of them a command writes:
  image:  [batch, groups * inputs, height, width]
  filter: [groups * outputs, inputs, taps_y, taps_x]
  output: [batch, groups * outputs, rows, cols]
group g joins filters g * outputs + o and image channels g * inputs + i. tap (v, u) of the filter at output pixel
(r, c) falls on image row r * stride_y + v * pitch_y - top and column c * stride_x + u * pitch_x - left.
conv_output sums tap times pixel over i, v and u, conv_image over o and every (r, c, v, u) that falls on the pixel,
and conv_filter over the batch, r and c, so each gradient is the exact transpose of the output in that operand

a tap that falls outside the image reads zero and contributes nothing. the border is therefore never stored, its
lower and right sides follow from the extents, and windows need neither cover the image nor touch it. a range of
batches, groups, filters, channels, rows, columns or taps is a convolution again, with moved offsets and either a
smaller top and left or a shorter image, which is how a device splits work too large for one submission

a sequence is an image of height one. every extent, stride and pitch is positive

an operand a command reads may repeat one element along an axis through a stride of zero. an average over windows is a
convolution in this way: one group for each channel, one tap repeated over the filter, and alpha divided by the taps

the two pooling commands lay the windows of a filter over the image without having one. every channel is a group with
one input and one output, so image and output have the shapes above. here the border and whatever else lies outside the
image holds negative infinity. pool_max takes the greatest value the taps of a window meet, and nan where one of them
is nan. a tap ties when the greatest value is not above what it meets, so a window with a nan ties in every tap, and
border ties only there and in a window that meets nothing above negative infinity. pool_max_grad gives every pixel the
sum, over the taps that meet it and tie, of the gradient of their window divided by the ties of that window. the share
of a tap outside the image is lost. a range of batches, channels, rows or columns is a pooling again, as above

| Field | Type | |
| :--- | :--- | :--- |
| `batch` | `usize` | images |
| `groups` | `usize` | separate groups of channels, one per channel for a depthwise convolution |
| `inputs` | `usize` | image channels each group reads |
| `outputs` | `usize` | filters in each group |
| `height` | `usize` | image rows |
| `width` | `usize` | image columns |
| `taps_y` | `usize` | filter rows |
| `taps_x` | `usize` | filter columns |
| `rows` | `usize` | output rows |
| `cols` | `usize` | output columns |
| `stride_y` | `usize` | image rows between neighbouring output rows |
| `stride_x` | `usize` | image columns between neighbouring output columns |
| `pitch_y` | `usize` | image rows between neighbouring filter rows |
| `pitch_x` | `usize` | image columns between neighbouring filter columns |
| `top` | `usize` | rows of zeros above the image |
| `left` | `usize` | columns of zeros before the image |

### Softmax

```mach
pub rec Softmax {
    scale:   f64;
    visible: usize;
}
```

how a softmax reads a row of scores: element k has probability exp(scale * a[k] + b[k]) over the sum of these

a row past its visible elements has probability zero there, whatever they hold. a row whose visible terms are all
negative infinity has no distribution and is nan

| Field | Type | |
| :--- | :--- | :--- |
| `scale` | `f64` | factor of the scores |
| `visible` | `usize` | elements the first row of each matrix sees, at least one, and every row after it sees one more. inner lets every row see all of them |

### Adam

```mach
pub rec Adam {
    scale:   f64;
    penalty: f64;
    keep:    f64;
    beta1:   f64;
    beta2:   f64;
    step:    f64;
    epsilon: f64;
    round:   DType;
}
```

fused Adam/AdamW step parameters

adam ignores alpha, beta, b and bias. y, m (more[0]) and v (more[1]) share single or double precision and use
normal strides over dims; a is a real tensor no wider than y

| Field | Type | |
| :--- | :--- | :--- |
| `scale` | `f64` | factor applied to the incoming gradient |
| `penalty` | `f64` | L2 weight decay added into the effective gradient |
| `keep` | `f64` | multiplicative shrinkage kept on the parameter before the update |
| `beta1` | `f64` | first moment decay |
| `beta2` | `f64` | second moment decay |
| `step` | `f64` | bias-corrected step size subtracted from the parameter |
| `epsilon` | `f64` | bias-corrected stabilizer added to the root of the second moment |
| `round` | `DType` | real precision checked for overflow in check mode |

### Pointwise

```mach
pub tag Pointwise: u8 {
    fill;
    copy;
    add;
    sub;
    mul;
    div;
    weight;
    relu;
    step;
    sigmoid;
    tanh;
    exp;
    log;
    sqrt;
    silu;
    gelu;
    erf;
    gelu_erf;
    silu_grad;
    gelu_grad;
    erf_grad;
    gelu_erf_grad;
}
```

elementwise operations that carry no extra payload beyond Command's views, alpha and beta

| Case | Payload | |
| :--- | :--- | :--- |
| `fill` |  | every output element is alpha, no inputs are read |
| `copy` |  | a, converting between precisions |
| `add` |  | a + b |
| `sub` |  | a - b |
| `mul` |  | a * b |
| `div` |  | a / b |
| `weight` |  | zero when b is zero, otherwise a * b. suppresses non-finite masked values |
| `relu` |  | max(a, 0) |
| `step` |  | one where a is positive, otherwise zero |
| `sigmoid` |  | logistic function of a |
| `tanh` |  | hyperbolic tangent of a |
| `exp` |  | natural exponential of a |
| `log` |  | natural logarithm of a |
| `sqrt` |  | square root of a |
| `silu` |  | sigmoid linear unit |
| `gelu` |  | Gaussian error linear unit with the tanh approximation |
| `erf` |  | Gaussian error function |
| `gelu_erf` |  | Gaussian error linear unit with the error function |
| `silu_grad` |  | incoming gradient times the slope of silu at the first operand |
| `gelu_grad` |  | incoming gradient times the slope of gelu at the first operand |
| `erf_grad` |  | incoming gradient times the slope of erf at the first operand |
| `gelu_erf_grad` |  | incoming gradient times the slope of gelu_erf at the first operand |

### Adaptive

```mach
pub rec Adaptive {
    epsilon: f64;
}
```

parameters of an adaptive update, a / (sqrt(b) + epsilon)

| Field | Type | |
| :--- | :--- | :--- |
| `epsilon` | `f64` | stabilizer added outside the square root |

### Contraction

```mach
pub tag Contraction: u8 {
    product;
    q4;
    q4_min;
    q8;
}
```

inner-product contractions along Command.inner

| Case | Payload | |
| :--- | :--- | :--- |
| `product` |  | sum over k of a[k] * b[k] |
| `q4` |  | product with packed four-bit weight rows in b |
| `q4_min` |  | product with packed asymmetric four-bit (scale and min) weight rows in b |
| `q8` |  | product with packed eight-bit weight rows in b |

### Reduction

```mach
pub tag Reduction: u8 {
    sum;
    maximum;
}
```

reductions along Command.inner

| Case | Payload | |
| :--- | :--- | :--- |
| `sum` |  | sum over k of a[k] |
| `maximum` |  | maximum over k of a[k] |

### Indexed

```mach
pub tag Indexed: u8 {
    gather;
    scatter;
}
```

indexed row operations

| Case | Payload | |
| :--- | :--- | :--- |
| `gather` |  | a at row b, where b holds int32 row numbers and a.step is the row stride |
| `scatter` |  | segmented row sums described by an int32 plan in b, see Command |

### NormKind

```mach
pub tag NormKind: u8 {
    rms;
    layer;
}
```

kind of row normalization

| Case | Payload | |
| :--- | :--- | :--- |
| `rms` |  | root mean square normalization with gain |
| `layer` |  | centered layer normalization with gain |

### Norm

```mach
pub rec Norm {
    kind:    NormKind;
    epsilon: f64;
}
```

parameters of a row normalization command

| Field | Type | |
| :--- | :--- | :--- |
| `kind` | `NormKind` | rms or layer normalization |
| `epsilon` | `f64` | stabilizer added inside the square root |

### Entropy

```mach
pub tag Entropy: u8 {
    loss;
    grad;
}
```

sparse cross-entropy row operations

| Case | Payload | |
| :--- | :--- | :--- |
| `loss` |  | negative log likelihood from logits |
| `grad` |  | softmax minus the target indicator |

### ConvolveTarget

```mach
pub tag ConvolveTarget: u8 {
    output;
    image;
    filter;
}
```

which operand a convolution command writes

| Case | Payload | |
| :--- | :--- | :--- |
| `output` |  | output channels from an image in a and filters in b |
| `image` |  | gradient of the image, or transposed convolution, from an output in a and filters in b |
| `filter` |  | gradient of the filters from an image in a and an output in b |

### Convolve

```mach
pub rec Convolve {
    target: ConvolveTarget;
    shape:  Convolution;
}
```

parameters of a convolution command

| Field | Type | |
| :--- | :--- | :--- |
| `target` | `ConvolveTarget` | operand written by the command |
| `shape` | `Convolution` | relation of the image, filter bank and output |

### PoolTarget

```mach
pub tag PoolTarget: u8 {
    output;
    image;
}
```

which operand a pooling command writes

| Case | Payload | |
| :--- | :--- | :--- |
| `output` |  | greatest pixel of every window over an image in a |
| `image` |  | gradient of the image in a from a gradient b of its greatest pixels |

### Pool

```mach
pub rec Pool {
    target: PoolTarget;
    shape:  Convolution;
}
```

parameters of a pooling command

| Field | Type | |
| :--- | :--- | :--- |
| `target` | `PoolTarget` | operand written by the command |
| `shape` | `Convolution` | windows over the image |

### Access

```mach
pub tag Access: u8 {
    read;
    write;
    read_write;
}
```

how a custom kernel accesses one bound buffer

write means the kernel does not read old contents, not permission to discard them: any element the kernel does not
write keeps its prior value, so partial-output kernels require tensor.zeros rather than tensor.blank

| Case | Payload | |
| :--- | :--- | :--- |
| `read` |  | kernel only reads the buffer |
| `write` |  | kernel writes without reading prior values; unwritten elements keep their prior values |
| `read_write` |  | kernel reads and writes the buffer |

### Binding

```mach
pub rec Binding {
    buffer: *Buffer;
    access: Access;
}
```

one whole-buffer binding at byte offset zero for a custom kernel

| Field | Type | |
| :--- | :--- | :--- |
| `buffer` | `*Buffer` | live device allocation bound in full from byte zero |
| `access` | `Access` | how the kernel accesses this buffer |

### Kernel

```mach
pub rec Kernel {
    device:    *Device;
    handle:    ptr;
    release:   fun(ptr, ptr);
    bindings:  usize;
    param_len: usize;
}
```

backend-compiled custom compute kernel owned by its caller

treat a Kernel as move-only (do not copy it by value); release it exactly once with release_kernel.
submit checks that Custom.count and Custom.param_len match the shape recorded here

| Field | Type | |
| :--- | :--- | :--- |
| `device` | `*Device` | device that owns the compiled kernel |
| `handle` | `ptr` | opaque backend kernel handle |
| `release` | `fun(ptr, ptr)` | backend destructor taking (device.context, handle), called once by release_kernel |
| `bindings` | `usize` | exact number of buffer bindings the kernel expects |
| `param_len` | `usize` | exact parameter block length in bytes the kernel expects |

### Custom

```mach
pub rec Custom {
    kernel:    *Kernel;
    bindings:  *Binding;
    count:     usize;
    grid:      [3]u32;
    params:    ptr;
    param_len: usize;
}
```

payload for dispatching a backend-defined custom compute kernel

dispatch copies or records bindings[0..count] and params[0..param_len] before returning and never retains pointers
to the Command, kernel, bindings array or params buffer (it may retain buffer and kernel.handle references for
queued work). a grid or param_len exceeding device limits makes dispatch return zero rather than clamping

| Field | Type | |
| :--- | :--- | :--- |
| `kernel` | `*Kernel` | compiled kernel targeting the destination device |
| `bindings` | `*Binding` | ordered whole-buffer bindings, nil only when count is zero |
| `count` | `usize` | number of bindings, must equal kernel.bindings |
| `grid` | `[3]u32` | workgroup counts along x, y and z; any zero axis is a valid no-op |
| `params` | `ptr` | raw parameter bytes, nil only when param_len is zero |
| `param_len` | `usize` | byte length of params, must equal kernel.param_len |

### Rotate

```mach
pub rec Rotate {
    inverse: u1;
}
```

rotation direction for paired rotary turns

| Field | Type | |
| :--- | :--- | :--- |
| `inverse` | `u1` | zero for forward rotation (a cos - b sin, b cos + a sin), one for inverse |

### Sdpa

```mach
pub rec Sdpa {
    scale:   f64;
    visible: usize;
    depth:   usize;
    group:   usize;
    starts:  View;
}
```

scaled dot-product attention over 4-D operands: queries a [batch, heads, rows, depth], keys b [batch, kv, keys, depth],
read-only values more[0] [batch, kv, keys, value_depth], optional additive score bias broadcast over [batch, heads, rows, keys],
output y [batch, heads, rows, value_depth] matching dims and inner = keys >= 1, and optional natural log-sum-exp
output more[1] [batch, heads, rows, 1] written without alpha or beta

each query head h in 0..heads reads key/value head h / group, where kv = heads / group. row r in 0..rows sees
min(visible + r, inner) keys; a visible prefix of all negative infinity produces NaN in y and more[1], and every view
walks its own four axes via strides[0..3] with zero strides to broadcast on inputs. written outputs share no element
with any input or with each other

packed causal self-attention sets visible to one, keys equal to rows and bias absent. starts is an int32
view indexed by batch, query head and row, with at most 2^31 rows and unit row stride. heads share one vector
(zero head stride), though separate sequences can be folded into the head axis. row r reads keys in
[starts[r], r]. the first entry is zero and each next entry repeats the previous one or equals its own
row number. the producer validates these values before upload. keep the same read-only storage alive
through sdpa_grad, just as for Q, K and V. no output may share its buffer

| Field | Type | |
| :--- | :--- | :--- |
| `scale` | `f64` | factor multiplying each dot-product score before adding bias |
| `visible` | `usize` | elements of the first query row that are visible, at least one and at most inner |
| `depth` | `usize` | positive query/key contraction extent (inner extent of a and b) |
| `group` | `usize` | positive query heads per key/value head, dividing dims[1] |
| `starts` | `View` | optional document starts [batch, heads, rows, 1], nil for ordinary attention |

### SdpaGrad

```mach
pub rec SdpaGrad {
    sdpa: Sdpa;
    dk:   View;
    dv:   View;
    lse:  View;
}
```

gradients of scaled dot-product attention into optional destinations dQ (y), dK (dk), and dV (dv)

command dims are [batch, heads, rows, value_depth] and inner = keys >= 1. a holds Q, b holds K, more[0] holds V,
more[1] holds incoming output gradient dY [batch, heads, rows, value_depth], more[2] holds forward attention output
Y [batch, heads, rows, value_depth], bias is an optional read-only score bias broadcast over [batch, heads, rows, keys],
and lse is the precomputed natural log-sum-exp [batch, heads, rows, 1] from forward sdpa. at least one of
y, dk, or dv must name a buffer, and alpha and beta apply once per written output element

| Field | Type | |
| :--- | :--- | :--- |
| `sdpa` | `Sdpa` | forward attention extents, scale, visibility, GQA ratio and optional document starts |
| `dk` | `View` | optional destination [batch, kv, keys, depth], nil to omit dK |
| `dv` | `View` | optional destination [batch, kv, keys, value_depth], nil to omit dV |
| `lse` | `View` | precomputed forward natural log-sum-exp [batch, heads, rows, 1] |

### Dropout

```mach
pub rec Dropout {
    key:       u64;
    offset:    u64;
    threshold: u32;
}
```

deterministic Philox4x32-10 dropout mask over logical row-major coordinates

element i = offset + (((i0 * d1 + i1) * d2 + i2) * d3 + i3) draws philox.element(key, i). when the word is strictly
below threshold, op(a) is zero; otherwise op(a) is a (with NaN/Inf masked cleanly to zero when dropped), and
y = alpha * op(a) + beta * y

| Field | Type | |
| :--- | :--- | :--- |
| `key` | `u64` | 64-bit Philox4x32-10 key for this call |
| `offset` | `u64` | starting logical element index (advanced when leading outer axes split into multiple dispatches) |
| `threshold` | `u32` | exclusive 32-bit unsigned drop cutoff floor(p * 2^32) |

### Kind

```mach
pub tag Kind: u8 {
    pointwise: Pointwise;
    affine;
    rotate:   Rotate;
    adaptive: Adaptive;
    unary:    fun(f64) f64;
    binary:   fun(f64, f64) f64;
    contract: Contraction;
    reduce:   Reduction;
    indexed:  Indexed;
    norm:     Norm;
    entropy:  Entropy;
    softmax:  Softmax;
    softmax_grad;
    windows:   Window;
    convolve:  Convolve;
    pool:      Pool;
    adam:      Adam;
    dropout:   Dropout;
    sdpa:      Sdpa;
    sdpa_grad: SdpaGrad;
    argmax;
    topk;
    custom: Custom;
}
```

structured command family holding every operation-specific payload by value

| Case | Payload | |
| :--- | :--- | :--- |
| `pointwise` | `Pointwise` | elementwise operations without extra payload (zero-initializes to fill) |
| `affine` |  | a * b + b', where b' is b.step elements after b |
| `rotate` | `Rotate` | paired rotary turn of (a, a + a.step) by (b, b + b.step) into (y, y + y.step) |
| `adaptive` | `Adaptive` | a / (sqrt(b) + epsilon) |
| `unary` | `fun(f64) f64` | caller-provided scalar map of a, host backends only |
| `binary` | `fun(f64, f64) f64` | caller-provided scalar zip of a and b, host backends only |
| `contract` | `Contraction` | dense or packed inner-product contractions |
| `reduce` | `Reduction` | sum or maximum along inner |
| `indexed` | `Indexed` | gather or segmented scatter |
| `norm` | `Norm` | rms or layer normalization over dense rows of width inner |
| `entropy` | `Entropy` | sparse cross-entropy loss or gradient over dense rows of width inner |
| `softmax` | `Softmax` | probabilities of a row of scores |
| `softmax_grad` |  | gradient of scores with probabilities a from gradient b |
| `windows` | `Window` | ordered copies for each filter tap |
| `convolve` | `Convolve` | convolution output, image gradient or filter gradient |
| `pool` | `Pool` | max pooling output or image gradient |
| `adam` | `Adam` | fused Adam/AdamW update over y, m (more[0]) and v (more[1]), or overflow check into more[2] |
| `dropout` | `Dropout` | deterministic Philox4x32-10 dropout mask over logical row-major coordinates |
| `sdpa` | `Sdpa` | scaled dot-product attention with queries a, keys b, read-only values more[0], optional bias, and optional lse more[1] |
| `sdpa_grad` | `SdpaGrad` | gradients of scaled dot-product attention over a (Q), b (K), more[0] (V), more[1] (dY), more[2] (Y) |
| `argmax` |  | greatest element (y) and its int32 index (more[0]) along 0..inner of a |
| `topk` |  | top k = dims[3] descending (value y, int32 index more[0]) pairs along 0..inner of a |
| `custom` | `Custom` | backend-defined compute kernel dispatch carrying transient bindings and parameter pointers |

### Command

```mach
pub rec Command {
    kind:  Kind;
    a:     View;
    b:     View;
    y:     View;
    bias:  View;
    more:  [MORE]View;
    dims:  [RANK]usize;
    inner: usize;
    alpha: f64;
    beta:  f64;
}
```

one dispatch over a rank-four output space: y = alpha * (op(a, b) + bias) + beta * y

the bias is an operand of its own, and a command without one names no buffer for it. it is one more term of the
contraction: it joins the sum once, before alpha, and is stored in any real precision. a device that divides a
contraction gives it to exactly one part, and one that keeps partial sums apart adds it where they are joined. only
commands whose device supports a bias for that exact operation and operand precisions carry one, and submit refuses any other

a convolution takes one term for each channel of the image or output it writes, bias.strides[1] apart, and its other
strides are zero. a range of those channels moves the offset of the bias with that of y. conv_filter takes none

for scatter the output space is [1, 1, segments, columns] and b holds the plan
[rows of each segment | segment starts, one more than segments | source rows in segment order].
segment s adds source rows starts[s] to starts[s + 1] into row rows[s] of y, using a.step and y.step
as row strides and the last strides for columns. rows are distinct, so no two writers overlap

q4, q4_min and q8 multiply inner contiguous features of a by the packed row starting at word b, whose storage is int32.
a row is one block for every 32 features, the last one padded, laid out as smll.backend.packing says

rowwise commands use [matrices, matrices, rows, 1] and one contiguous row of inner values of a per coordinate.
b is a gain vector for normalization, one int32 index per row for entropy, an optional row of terms b.step apart
for softmax and a contiguous row for softmax_grad. entropy emits one scalar per row, the other row operations
emit inner contiguous values

the strides of every view of a convolution or pooling command walk that operand's own four axes in the order
Convolution lists them, those of the bias the axes of y, and dims are the extents of the operand it writes. y shares
no element with a, b or the bias

for rotate, dims spans pair coordinates [d0, d1, d2, half]; a.step, b.step and y.step lead to the second element of
each pair. each coordinate reads u = a[pa], v = a[pa + a.step], cos = b[pb], sin = b[pb + b.step] and writes
y[py] = alpha * (u * cos - way * v * sin) + beta * y[py] and
y[py + y.step] = alpha * (v * cos + way * u * sin) + beta * y[py + y.step], with way = +1 when inverse is zero and -1
otherwise. y writes each element at most once across both halves and may alias a only with identical layout (in place)

argmax and topk rank elements along 0..inner of a under the strict total order before(va, ia, vb, ib):
non-NaN precedes NaN, higher numeric value precedes lower, and equal numeric values (including -0.0 == +0.0 and +/-inf)
or two NaNs prefer the lower index. argmax reduces 0..inner per [d0, d1, d2, d3], writing the winning value to y and
its index to more[0]. topk requires a.strides[3] == 0 and k = dims[3] in 1..=inner, writing descending-rank pairs
(y, more[0]) for ranks 0..k-1 per [d0, d1, d2]. both require inner in 1..=0x80000000, real a and y, int32 more[0],
and ignore alpha, beta, b and bias. y and more[0] share no element with a or each other and address each element at most once

every operation-specific payload lives inside kind across its 23 families (Custom pointers are transient to dispatch);
adam, argmax and topk ignore alpha, beta, b and bias

| Field | Type | |
| :--- | :--- | :--- |
| `kind` | `Kind` | command family and its by-value payload |
| `a` | `View` | first input |
| `b` | `View` | second input or index plan, unused by unary operations |
| `y` | `View` | output, addressing each element at most once |
| `bias` | `View` | terms added to the result of the operation over the output coordinates, without a buffer for none |
| `more` | `[MORE]View` | extra views fixed per operation (see extra_views and writes_more), walked with normal strides over dims unless noted otherwise. for adam, more[0] is m, more[1] is v, and an optional more[2] is a stride-zero sticky int32 flag raised to one (never cleared) on any non-finite m, v or w or rounding overflow in y or round, leaving y, m and v untouched. for sdpa, more[0] is read-only V [batch, kv, keys, value_depth] and optional more[1] is natural log-sum-exp [batch, heads, rows, 1] written without alpha or beta. for sdpa_grad, more[0] is V, more[1] is dY and more[2] is Y (all read-only). for argmax and topk, more[0] holds int32 winning indices |
| `dims` | `[RANK]usize` | output extents, leading axes padded with one |
| `inner` | `usize` | required to be at least one for contract, reduce, norm, entropy, softmax, softmax_grad, sdpa, sdpa_grad, argmax and topk (at most 0x80000000 for argmax and topk); for indexed.scatter, inner holds the segment-plan length |
| `alpha` | `f64` | scale applied to the operation result, or the value written by fill |
| `beta` | `f64` | scale applied to the previous output, zero to overwrite without reading |

### Memory

```mach
pub rec Memory {
    live:          usize;
    reserved:      usize;
    peak_live:     usize;
    peak_reserved: usize;
}
```

device buffer capacity in bytes, including size class rounding

| Field | Type | |
| :--- | :--- | :--- |
| `live` | `usize` | capacity in use by tensors |
| `reserved` | `usize` | live and spare capacity held by tapes |
| `peak_live` | `usize` | greatest live capacity since the last reset of the peaks |
| `peak_reserved` | `usize` | greatest reserved capacity over that interval |

### Work

```mach
pub rec Work {
    query: Query;
    dims:  [RANK]usize;
    inner: usize;
}
```

one submitted command recorded by the profiler

| Field | Type | |
| :--- | :--- | :--- |
| `query` | `Query` | operation and the precision of its operands |
| `dims` | `[RANK]usize` | output extents, for a custom kernel its grid followed by ones |
| `inner` | `usize` | that of the command |

### Timed

```mach
pub tag Timed: u8 {
    command:  Work;
    transfer: usize;
}
```

what a sample timed

| Case | Payload | |
| :--- | :--- | :--- |
| `command` | `Work` | one command, however many dispatches the backend made of it |
| `transfer` | `usize` | bytes copied on the device |

### Sample

```mach
pub rec Sample {
    label:       *u8;
    timed:       Timed;
    start_ns:    u64;
    duration_ns: u64;
}
```

one device timing record written into the caller's sample array by Profiler.stop

| Field | Type | |
| :--- | :--- | :--- |
| `label` | `*u8` | that of the profiler when the work was submitted, nil for none |
| `timed` | `Timed` | command or transfer timed |
| `start_ns` | `u64` | device time since an origin shared by the samples of one run |
| `duration_ns` | `u64` | from the start of its first dispatch to the end of its last |

### Profiler

```mach
pub rec Profiler {
    start: fun(ptr, *Sample, usize) u1;
    label: fun(ptr, *u8);
    stop:  fun(ptr, *usize) u1;
}
```

optional hooks for asynchronous device timing, all nil on a device that cannot time its work

a run starts without a label. samples stand in the order of submission, and work that dispatch or
transfer refuses is neither recorded nor counted. past the capacity work runs untimed and is only
counted. the caller keeps the sample array and every label alive until profile_stop or close, so
backends do not copy strings. profiling adds no barrier and changes no order. a device that cannot
time (for example, timestampValidBits of zero on the queue) leaves the hooks nil or refuses start

| Field | Type | |
| :--- | :--- | :--- |
| `start` | `fun(ptr, *Sample, usize) u1` | time what is submitted from here on into an array of so many samples, zero when it is running already |
| `label` | `fun(ptr, *u8)` | name what is submitted from here on, nil for none |
| `stop` | `fun(ptr, *usize) u1` | called once the device is synchronized. fill in the times, forget the array and give the number of commands and transfers seen, which may exceed the array |

### Device

```mach
pub rec Device {
    context:     ptr;
    supports:    fun(ptr, *Query) u1;
    allocate:    fun(ptr, *std.allocator.Allocator, *Buffer) u1;
    release:     fun(ptr, *Buffer);
    transfer:    fun(ptr, *Buffer, usize, ptr, usize, u1) u1;
    dispatch:    fun(ptr, *Command) u1;
    synchronize: fun(ptr) u1;
    close:       fun(ptr);
    pending:     u1;
    users:       usize;
    memory:      Memory;
    profiler:    Profiler;
    label:       *u8;
    packed_sdpa: u1;
}
```

one open device. serialize access and keep its address stable until close

tapes keep buffers across reset and reuse them for requests of equal precision and size, clearing each
with a fill command of zero first. buffers of a precision whose fill is unsupported are released on reset

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | backend-owned state |
| `supports` | `fun(ptr, *Query) u1` | whether the device runs one exact command described by a query. callers must ask through backend.supports, which validates operand slots and fixed index precisions first; the device may not keep the pointer to the query after returning |
| `allocate` | `fun(ptr, *std.allocator.Allocator, *Buffer) u1` | create zeroed storage, drawing any metadata from the given allocator, which outlives the buffer |
| `release` | `fun(ptr, *Buffer)` | destroy a buffer and return its metadata once no submitted command can still use it |
| `transfer` | `fun(ptr, *Buffer, usize, ptr, usize, u1) u1` | host transfer at a byte offset ordered after submitted commands, upload when the last argument is one; a download returns once its bytes are in host memory |
| `dispatch` | `fun(ptr, *Command) u1` | submit a validated command, retaining only buffer and kernel.handle references for queued work; copy Custom bindings and params before returning, never retain pointers into the command, kernel, bindings or params, and return zero (never clamping) when a grid or parameter block exceeds device limits |
| `synchronize` | `fun(ptr) u1` | wait for outstanding commands, nil for synchronous execution |
| `close` | `fun(ptr)` | release the device context after all attached callers have detached |
| `pending` | `u1` | whether synchronization is required before host access |
| `users` | `usize` | number of attached callers on a device with close, maintained via attach and detach |
| `memory` | `Memory` | aggregate buffer usage across attached tapes |
| `profiler` | `Profiler` | optional device timing hooks, all nil when unsupported |
| `label` | `*u8` | current profiling label set via profile_label, nil when none |
| `packed_sdpa` | `u1` | opt in to queries with document starts. supports still decides each direction and layout |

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

### activation_gradient

```mach
pub fun activation_gradient(op: Operation) u1
```

identify activation kernels that read an incoming gradient as their second operand

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | one for a fused activation backward pass |

### convolution

```mach
pub fun convolution(op: Operation) u1
```

identify the commands that relate an image, a filter bank and an output

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | one for the three operations Convolution describes |

### pooling

```mach
pub fun pooling(op: Operation) u1
```

identify the commands that take the greatest pixel of windows, and its gradient

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | one for the two pooling operations Convolution describes |

### floating_only

```mach
pub fun floating_only(op: Operation) u1
```

whether a kernel requires floating-point storage for its output

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | true for the fused floating-point activations, row operations, packed products, convolutions, pooling, affine, rotate, adam, sdpa, sdpa_grad, argmax and topk |

### extra_views

```mach
pub fun extra_views(op: Operation) usize
```

number of extra views in Command.more used by an operation (inputs or outputs)

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | fixed count of additional views beyond a, b and y |

### writes_more

```mach
pub fun writes_more(op: Operation, slot: usize) u1
```

whether extra view slot in Command.more is written by an operation

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| `slot` | zero-based index in Command.more |
| **returns** | one when the operation writes to more[slot], zero when unused or read-only |

### extra_outputs

```mach
pub fun extra_outputs(op: Operation) usize
```

number of extra output views in Command.more used by an operation

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | fixed count of additional written views beyond y, zero for single-output operations |

### wrote

```mach
pub fun wrote(buffer: *Buffer)
```

note that the values of an allocation may change. submit and transfer do so themselves, so only code that
stores through the host mapping calls it

| Parameter | |
| :--- | :--- |
| `buffer` | allocation about to be written, nil for none |

### image_dims

```mach
pub fun image_dims(s: *Convolution) [RANK]usize
```

shape of the image a convolution relates

| Parameter | |
| :--- | :--- |
| `s` | convolution |
| **returns** | batch, channels, rows and columns |

### filter_dims

```mach
pub fun filter_dims(s: *Convolution) [RANK]usize
```

shape of the filter bank a convolution relates

| Parameter | |
| :--- | :--- |
| `s` | convolution |
| **returns** | filters, channels each one reads, rows and columns |

### output_dims

```mach
pub fun output_dims(s: *Convolution) [RANK]usize
```

shape of the output a convolution relates

| Parameter | |
| :--- | :--- |
| `s` | convolution |
| **returns** | batch, filters, rows and columns |

### reset_peaks

```mach
pub fun reset_peaks(m: *Memory)
```

begin a new measurement window without changing the buffers

| Parameter | |
| :--- | :--- |
| `m` | device or tape counters |

### size

```mach
pub fun size(dtype: DType) usize
```

bytes per element of a representation

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| **returns** | element size in bytes |

### real

```mach
pub fun real(dtype: DType) u1
```

whether a representation holds real numbers

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| **returns** | zero for integer representations |

### accumulation

```mach
pub fun accumulation(dtype: DType) DType
```

precision for persistent gradients, master weights and optimizer arithmetic

| Parameter | |
| :--- | :--- |
| `dtype` | model storage precision |
| **returns** | single for either 16-bit format, otherwise the original precision |

### load

```mach
pub fun load(dtype: DType, data: ptr, index: usize) f64
```

decode one element of host-visible storage

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| `data` | first element of the storage |
| `index` | element index |
| **returns** | value widened to binary64 |

### store

```mach
pub fun store(dtype: DType, data: ptr, index: usize, value: f64)
```

encode one element of host-visible storage, rounding to the representation

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| `data` | first element of the storage |
| `index` | element index |
| `value` | value to store; for integers, truncated toward zero, clamped to the type's range, with NaN stored as 0 |

### recode

```mach
pub fun recode(to: DType, out: ptr, from: DType, data: ptr, n: usize)
```

convert aligned elements from one representation to another, rounding as store does

| Parameter | |
| :--- | :--- |
| `to` | representation of the destination |
| `out` | first destination element |
| `from` | representation of the source |
| `data` | first source element, not overlapping the destination |
| `n` | element count |

### operation

```mach
pub fun operation(kind: *Kind) Operation
```

flat Operation tag corresponding to a command's structured kind

| Parameter | |
| :--- | :--- |
| `kind` | command family and its payload |
| **returns** | Operation corresponding to kind |

### operation_name

```mach
pub fun operation_name(op: Operation) *u8
```

static lowercase name of an operation

| Parameter | |
| :--- | :--- |
| `op` | operation to name |
| **returns** | case name as declared on Operation |

### command

```mach
pub fun command(kind: Kind) Command
```

a command for one structured kind with unit scale that overwrites its output

| Parameter | |
| :--- | :--- |
| `kind` | command family and its by-value payload |
| **returns** | command whose views and extents the caller fills in |

### same

```mach
pub fun same(a: DType, b: DType) u1
```

whether two element types are one

| Parameter | |
| :--- | :--- |
| `a` | first type |
| `b` | second type |
| **returns** | one when they are |

### query

```mach
pub fun query(c: *Command) Query
```

exact query describing one command

| Parameter | |
| :--- | :--- |
| `c` | command to inspect, nil for a zeroed query |
| **returns** | query carrying every non-nil buffer slot's precision, and the extents of an attention |

### supports

```mach
pub fun supports(d: *Device, q: *Query) u1
```

whether a device runs one exact command described by a query

| Parameter | |
| :--- | :--- |
| `d` | live device |
| `q` | exact query, validated before asking the backend |
| **returns** | one when the query is valid and the device accepts it, zero otherwise |

### convolves

```mach
pub fun convolves(d: *Device, dtype: DType) u1
```

whether a device runs all three convolution commands with outputs of a precision

the three are one capability, since the gradient of each of them is the other two

| Parameter | |
| :--- | :--- |
| `d` | live device |
| `dtype` | output precision |
| **returns** | zero when any of them is missing |

### pools

```mach
pub fun pools(d: *Device, y: DType, a: DType) u1
```

whether a device runs both pooling commands with outputs of precision y and inputs of precision a

the two are one capability, so a forward pass that uses one can rely on the other

| Parameter | |
| :--- | :--- |
| `d` | live device |
| `y` | output precision |
| `a` | input precision |
| **returns** | zero when either is missing |

### count

```mach
pub fun count(c: *Command) usize
```

number of output elements a command addresses

| Parameter | |
| :--- | :--- |
| `c` | command with filled extents |
| **returns** | product of the extents |

### sync

```mach
pub fun sync(d: *Device) u1
```

wait for all outstanding operations on a device

| Parameter | |
| :--- | :--- |
| `d` | live device |
| **returns** | one on completion, zero on device failure |

### attach

```mach
pub fun attach(d: *Device) u1
```

attach one caller to a device that can close

| Parameter | |
| :--- | :--- |
| `d` | device to attach, or nil |
| **returns** | one on success or when the device cannot close, zero on nil or count overflow |

### detach

```mach
pub fun detach(d: *Device)
```

detach one caller from a device that can close

| Parameter | |
| :--- | :--- |
| `d` | device previously attached, or nil |

### close

```mach
pub fun close(d: *Device) u1
```

release an idle device, refusing to invalidate live attachments

| Parameter | |
| :--- | :--- |
| `d` | device opened through a driver |
| **returns** | one when released, zero if still in use or synchronization failed |

### release_kernel

```mach
pub fun release_kernel(k: *Kernel)
```

waits for queued work on the kernel's device, destroys backend state, detaches, and zeroes k

safe on nil or already-released kernels; continues teardown even if sync reports device loss

| Parameter | |
| :--- | :--- |
| `k` | kernel to release |

### profile_start

```mach
pub fun profile_start(d: *Device, samples: *Sample, capacity: usize) u1
```

start timing work submitted on d into a caller-owned sample array

| Parameter | |
| :--- | :--- |
| `d` | device to profile |
| `samples` | caller-owned array kept alive until profile_stop or close, nil only when capacity is zero |
| `capacity` | number of entries in samples |
| **returns** | one when profiling started, zero when unsupported, already active or invalid |

### profile_label

```mach
pub fun profile_label(d: *Device, label: *u8)
```

set the label attached to subsequently submitted commands and transfers

| Parameter | |
| :--- | :--- |
| `d` | device being profiled |
| `label` | NUL-terminated label kept alive until profile_stop or close, nil for none |

### profile_current

```mach
pub fun profile_current(d: *Device) *u8
```

current profiling label set on d, or nil when none is set

| Parameter | |
| :--- | :--- |
| `d` | device to inspect, or nil |
| **returns** | last label passed to profile_label since profiling started, or nil |

### profile_stop

```mach
pub fun profile_stop(d: *Device, seen: *usize) u1
```

synchronize d, fill recorded samples, forget the array and report how many items were seen

still invokes the backend stop hook when synchronization fails, returning zero

| Parameter | |
| :--- | :--- |
| `d` | device being profiled |
| `seen` | optional output receiving the count of commands and transfers seen (may exceed capacity) |
| **returns** | one when both synchronization and stop succeeded, zero otherwise |

### tap

```mach
pub fun tap(c: *Command, w: *Window, r: usize, k: usize) Command
```

expand a window command into the copy for one tap

| Parameter | |
| :--- | :--- |
| `c` | window command |
| `w` | tap offsets of the window command |
| `r` | tap row |
| `k` | tap column |
| **returns** | copy with the tap offsets applied |

### submit

```mach
pub fun submit(c: *Command) u1
```

enqueue a command only when every operand resides on the destination device

| Parameter | |
| :--- | :--- |
| `c` | operation with validated extents and offsets |
| **returns** | one on submission, zero for unavailable operations, nil host callbacks, invalid operand precisions, an empty inner axis, unexpected extra outputs, foreign buffers or dispatch failure |

### transfer

```mach
pub fun transfer(buffer: *Buffer, offset: usize, host: ptr, size: usize, upload: u1) u1
```

copy a byte range between host memory and a device allocation in submission order

| Parameter | |
| :--- | :--- |
| `buffer` | live allocation |
| `offset` | first byte of the device range |
| `host` | readable source, free to reuse on return, or writable destination |
| `size` | byte count |
| `upload` | one for host to device after every submitted command, zero to read once they complete |
| **returns** | one on success, zero on invalid range or transfer failure |

