[smll](README.md) / **optim**

# smll.optim

parameter updates and gradient clearing. initialize the optimizer after registering all parameters

Source: [`src/optim.mach`](../../src/optim.mach)

Uses types from [`smll.tensor`](tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Method`](#method) | `tag` | update rule selected for every parameter |
| [`Optimizer`](#optimizer) | `rec` | optimizer state tied to a fixed parameter registry |
| [`State`](#state) | `rec` | optimizer state for one registered parameter |

| Functions | |
| :--- | :--- |
| [`init`](#init) | allocate optimizer state for the current parameter set |
| [`dnit`](#dnit) | release optimizer state while preserving the model |
| [`zero_grad`](#zero_grad) | clear accumulated gradients before a new training step |
| [`step`](#step) | preflight then apply updates to parameters that received gradients |

---

## Types

### Method

```mach
pub tag Method: u8 {
    sgd;
    adam;
}
```

update rule selected for every parameter

| Case | Payload | |
| :--- | :--- | :--- |
| `sgd` |  | plain stochastic gradient descent |
| `adam` |  | bias-corrected adaptive moments |

### Optimizer

```mach
pub rec Optimizer {
    model:  *Model;
    rate:   f64;
    method: Method;
    count:  usize;
    memory: smll.tensor.Tape;
    first:  *State;
}
```

optimizer state tied to a fixed parameter registry

| Field | Type | |
| :--- | :--- | :--- |
| `model` | `*Model` | borrowed model |
| `rate` | `f64` | positive learning rate for the next step |
| `method` | `Method` | update rule |
| `count` | `usize` | parameter count at initialization |
| `memory` | `smll.tensor.Tape` | arena for optimizer state |
| `first` | `*State` | head of the state list |

### State

```mach
pub rec State {
    param: *Parameter;
    m:     *f64;
    v:     *f64;
    beta1: f64;
    beta2: f64;
    next:  *State;
}
```

optimizer state for one registered parameter

| Field | Type | |
| :--- | :--- | :--- |
| `param` | `*Parameter` | borrowed model parameter |
| `m` | `*f64` | first moment array for Adam, nil for SGD |
| `v` | `*f64` | second moment array for Adam, nil for SGD |
| `beta1` | `f64` | accumulated first moment decay |
| `beta2` | `f64` | accumulated second moment decay |
| `next` | `*State` | next state in reverse registration order |

## Functions

### init

```mach
pub fun init(o: *Optimizer, m: *Model, method: Method, rate: f64) u1
```

allocate optimizer state for the current parameter set

| Parameter | |
| :--- | :--- |
| `o` | uninitialized destination |
| `m` | model that outlives the optimizer |
| `method` | update rule |
| `rate` | positive finite learning rate |
| **returns** | one on success, zero on invalid configuration or allocation failure |

### dnit

```mach
pub fun dnit(o: *Optimizer)
```

release optimizer state while preserving the model

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |

### zero_grad

```mach
pub fun zero_grad(m: *Model)
```

clear accumulated gradients before a new training step

| Parameter | |
| :--- | :--- |
| `m` | model whose parameters receive gradients |

### step

```mach
pub fun step(o: *Optimizer) u1
```

preflight then apply updates to parameters that received gradients

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |
| **returns** | one on success, zero without changes on invalid or nonfinite updates |

