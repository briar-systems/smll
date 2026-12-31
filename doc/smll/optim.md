[smll](README.md) / **optim**

# smll.optim

parameter updates, learning rate schedules and gradient clearing on the model's device. initialize optimizers after registering all parameters

Source: [`src/optim.mach`](../../src/optim.mach)

Uses types from [`smll.tensor`](tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Sgd`](#sgd) | `rec` | stochastic gradient descent with optional heavy-ball or Nesterov momentum, as in PyTorch |
| [`Adam`](#adam) | `rec` | bias-corrected adaptive moments |
| [`RmsProp`](#rmsprop) | `rec` | root mean square scaling with optional momentum |
| [`Muon`](#muon) | `rec` | momentum with quintic Newton-Schulz orthogonalization for 2D weight matrices |
| [`Method`](#method) | `tag` | update rule applied to every trainable parameter |
| [`Steps`](#steps) | `rec` | piecewise-constant decay |
| [`Cosine`](#cosine) | `rec` | half-cosine decay that then holds its floor |
| [`Schedule`](#schedule) | `tag` | multiplier of the base rate as training advances, applied after warmup |
| [`Clip`](#clip) | `tag` | bound on the gradients a step consumes, leaving the stored gradients as backward wrote them |
| [`Optimizer`](#optimizer) | `rec` | optimizer state tied to a fixed parameter registry |
| [`Group`](#group) | `rec` | shared update settings copied to selected parameters |
| [`State`](#state) | `rec` | per-parameter state and its views of the shared scratch buffers |
| [`Update`](#update) | `tag` | outcome of a dynamically scaled optimizer step |
| [`Scaler`](#scaler) | `rec` | dynamic loss scale shared across training passes |
| [`Prepared`](#prepared) | `tag` | outcome of preparing an optimizer update without mutating parameters or optimizer state |
| [`Plan`](#plan) | `rec` | checked-out single-use optimizer update plan produced by prepare |

| Functions | |
| :--- | :--- |
| [`parameter_method`](#parameter_method) | return the effective update rule for one parameter state |
| [`reset_proofs`](#reset_proofs) | clear cached gradient norm and slot-version proofs across all parameter states |
| [`assign`](#assign) | assign a group to one parameter without resetting its moments or step count |
| [`sgd`](#sgd-1) | plain stochastic gradient descent |
| [`momentum`](#momentum) | heavy-ball momentum |
| [`adam`](#adam-1) | Adam with PyTorch's default hyperparameters |
| [`adamw`](#adamw) | AdamW with PyTorch's default hyperparameters |
| [`rmsprop`](#rmsprop-1) | RMSProp with PyTorch's default hyperparameters |
| [`muon`](#muon-1) | Muon with PyTorch's default hyperparameters |
| [`slots`](#slots) | number of state tensors a method keeps per parameter |
| [`same_kind`](#same_kind) | whether two methods select the same update rule variant |
| [`valid_method`](#valid_method) | whether a method holds finite, sound hyperparameters |
| [`init_with`](#init_with) | allocate optimizer state with per-parameter group selection on the model's device |
| [`init`](#init) | allocate optimizer state on the model's device for the current parameters |
| [`dnit`](#dnit) | release optimizer state while preserving the model |
| [`zero_grad`](#zero_grad) | clear accumulated gradients before a new training step |
| [`rate`](#rate) | learning rate the next step applies |
| [`current`](#current) | current unrounded parameter for an update or checkpoint |
| [`step`](#step) | apply updates to parameters that received gradients, or change nothing |
| [`scaler`](#scaler-1) | start with a power of two representable in every floating point format |
| [`scaler_valid`](#scaler_valid) | whether a loss scaler holds a sound scale, interval and clean counter |
| [`scaler_update`](#scaler_update) | adjust a loss scaler from the outcome of an optimizer step |
| [`scaled_step`](#scaled_step) | commit a finite update or discard overflowing gradients and halve the next loss scale |
| [`prepare`](#prepare) | prepare an optimizer update and check out a single-use plan without mutating parameters, slots, steps or bound |
| [`discard`](#discard) | release an active checked-out plan without changing parameters, slots, steps or bound |
| [`commit`](#commit) | apply and consume an active checked-out plan |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `FOREIGN` | `u64` | `~(0::u64)` | sentinel version marking a master weight or slot proof as out of date |
| `MAX_SLOTS` | `usize` | `2` | most state tensors one parameter keeps |
| `MAX_MUON_STEPS` | `usize` | `64` | most Newton-Schulz iterations one Muon step accepts |

## Types

### Sgd

```mach
pub rec Sgd {
    momentum:  f64;
    dampening: f64;
    nesterov:  u1;
    decay:     f64;
}
```

stochastic gradient descent with optional heavy-ball or Nesterov momentum, as in PyTorch

| Field | Type | |
| :--- | :--- | :--- |
| `momentum` | `f64` | velocity decay, zero for plain descent |
| `dampening` | `f64` | fraction of each gradient withheld from the velocity |
| `nesterov` | `u1` | look ahead along the velocity |
| `decay` | `f64` | L2 penalty added to the gradient |

### Adam

```mach
pub rec Adam {
    beta1:   f64;
    beta2:   f64;
    epsilon: f64;
    decay:   f64;
}
```

bias-corrected adaptive moments

| Field | Type | |
| :--- | :--- | :--- |
| `beta1` | `f64` | first moment decay |
| `beta2` | `f64` | second moment decay |
| `epsilon` | `f64` | positive stabilizer added to the root of the second moment |
| `decay` | `f64` | L2 penalty for adam, decoupled shrinkage for adamw |

### RmsProp

```mach
pub rec RmsProp {
    alpha:    f64;
    epsilon:  f64;
    momentum: f64;
    decay:    f64;
}
```

root mean square scaling with optional momentum

| Field | Type | |
| :--- | :--- | :--- |
| `alpha` | `f64` | squared gradient decay |
| `epsilon` | `f64` | positive stabilizer added to the root |
| `momentum` | `f64` | velocity decay, zero to apply the scaled gradient directly |
| `decay` | `f64` | L2 penalty added to the gradient |

### Muon

```mach
pub rec Muon {
    momentum: f64;
    nesterov: u1;
    decay:    f64;
    epsilon:  f64;
    steps:    usize;
}
```

momentum with quintic Newton-Schulz orthogonalization for 2D weight matrices

| Field | Type | |
| :--- | :--- | :--- |
| `momentum` | `f64` | velocity decay in [0, 1) |
| `nesterov` | `u1` | look ahead along the momentum buffer |
| `decay` | `f64` | decoupled weight decay |
| `epsilon` | `f64` | positive stabilizer added to the Frobenius norm |
| `steps` | `usize` | Newton-Schulz iteration count, between one and MAX_MUON_STEPS |

### Method

```mach
pub tag Method: u8 {
    sgd:     Sgd;
    adam:    Adam;
    adamw:   Adam;
    rmsprop: RmsProp;
    muon:    Muon;
}
```

update rule applied to every trainable parameter

| Case | Payload | |
| :--- | :--- | :--- |
| `sgd` | `Sgd` | gradient descent |
| `adam` | `Adam` | adaptive moments with an L2 penalty |
| `adamw` | `Adam` | adaptive moments with decoupled weight decay |
| `rmsprop` | `RmsProp` | root mean square scaling |
| `muon` | `Muon` | orthogonalized momentum for 2D weight matrices |

### Steps

```mach
pub rec Steps {
    every: u64;
    gamma: f64;
}
```

piecewise-constant decay

| Field | Type | |
| :--- | :--- | :--- |
| `every` | `u64` | steps between decays, positive |
| `gamma` | `f64` | factor applied at each decay |

### Cosine

```mach
pub rec Cosine {
    period: u64;
    floor:  f64;
}
```

half-cosine decay that then holds its floor

| Field | Type | |
| :--- | :--- | :--- |
| `period` | `u64` | steps from the base rate to the floor, positive |
| `floor` | `f64` | final fraction of the base rate |

### Schedule

```mach
pub tag Schedule: u8 {
    constant;
    steps:  Steps;
    cosine: Cosine;
}
```

multiplier of the base rate as training advances, applied after warmup

| Case | Payload | |
| :--- | :--- | :--- |
| `constant` |  | the base rate throughout |
| `steps` | `Steps` | multiply by gamma every few steps |
| `cosine` | `Cosine` | anneal smoothly to a floor |

### Clip

```mach
pub tag Clip: u8 {
    none;
    norm: f64;
}
```

bound on the gradients a step consumes, leaving the stored gradients as backward wrote them

| Case | Payload | |
| :--- | :--- | :--- |
| `none` |  | every gradient as it is |
| `norm` | `f64` | positive finite limit on the L2 norm over all gradients of the step, which scales each by limit / max(norm, limit) |

### Optimizer

```mach
pub rec Optimizer {
    model:       *Model;
    method:      Method;
    rate:        f64;
    schedule:    Schedule;
    warmup:      u64;
    clip:        Clip;
    steps:       u64;
    count:       usize;
    memory:      smll.tensor.Tape;
    first:       *State;
    flag:        *Tensor;
    zero:        *Tensor;
    peak:        *Tensor;
    norm:        *Tensor;
    partials:    *Tensor;
    spare:       *Tensor;
    status:      *Tensor;
    bound:       f64;
    plan_active: u1;
    plan_token:  u64;
    plan_lr:     f64;
    plan_scale:  f64;
    plan_bound:  f64;
}
```

optimizer state tied to a fixed parameter registry

| Field | Type | |
| :--- | :--- | :--- |
| `model` | `*Model` | borrowed model |
| `method` | `Method` | update rule |
| `rate` | `f64` | positive base learning rate |
| `schedule` | `Schedule` | multiplier of the base rate over time |
| `warmup` | `u64` | steps of linear ramp from zero before the schedule applies |
| `clip` | `Clip` | bound on the gradients of each step |
| `steps` | `u64` | completed steps since initialization |
| `count` | `usize` | registry size at initialization |
| `memory` | `smll.tensor.Tape` | tape on the model's device owning state, scratch and constants |
| `first` | `*State` | head of the state list |
| `flag` | `*Tensor` | scalar that turns non-finite when any candidate is non-finite |
| `zero` | `*Tensor` | scalar zero used to propagate non-finite values into flag |
| `peak` | `*Tensor` | largest gradient magnitude or the clip limit, whichever is larger, where the norm is measured in units of it |
| `norm` | `*Tensor` | sum of the squares of all gradients |
| `partials` | `*Tensor` | sums of the squares of up to RUN elements each, before they are added into norm |
| `spare` | `*Tensor` | scalar the peak is computed through |
| `status` | `*Tensor` | int32 scalar flag raised by fused Adam/AdamW overflow checks, nil when unfused |
| `bound` | `f64` | at least one and at least every moment and the root of every second moment, up to rounding. zero while unknown |
| `plan_active` | `u1` | one while a prepared plan is checked out or being prepared or committed |
| `plan_token` | `u64` | nonzero token identifying the active checked-out plan, zero while none is live |
| `plan_lr` | `f64` | captured scheduled learning rate for the active checked-out plan |
| `plan_scale` | `f64` | captured gradient clip factor for the active checked-out plan |
| `plan_bound` | `f64` | captured normalized moment bound for the active checked-out plan |

### Group

```mach
pub rec Group {
    method: Method;
    factor: f64;
}
```

shared update settings copied to selected parameters

| Field | Type | |
| :--- | :--- | :--- |
| `method` | `Method` | same algorithm and number of slots as the optimizer |
| `factor` | `f64` | positive multiplier of the scheduled rate, zero reserved for unassigned states |

### State

```mach
pub rec State {
    param:     *Parameter;
    master:    *Tensor;
    version:   u64;
    left:      u64;
    rounded:   *Tensor;
    slots:     [MAX_SLOTS]*Tensor;
    steps:     u64;
    candidate: *Tensor;
    proposed:  [MAX_SLOTS]*Tensor;
    work:      *Tensor;
    gradient:  *Tensor;
    muon_x:    *Tensor;
    muon_y:    *Tensor;
    muon_a:    *Tensor;
    muon_b:    *Tensor;
    group:     Group;
    next:      *State;
}
```

per-parameter state and its views of the shared scratch buffers

| Field | Type | |
| :--- | :--- | :--- |
| `param` | `*Parameter` | borrowed trainable parameter |
| `master` | `*Tensor` | full precision weight for 16-bit parameters, otherwise nil |
| `version` | `u64` | parameter value version the last accepted update left, which master represents. FOREIGN before one |
| `left` | `u64` | sum of the versions of the slots that the last accepted update left, FOREIGN before one |
| `rounded` | `*Tensor` | shared scratch for checking the proposed value in model precision |
| `slots` | `[MAX_SLOTS]*Tensor` | method state shaped like the parameter, nil past the method's slot count |
| `steps` | `u64` | updates applied to this parameter |
| `candidate` | `*Tensor` | scratch for the proposed value |
| `proposed` | `[MAX_SLOTS]*Tensor` | scratch for the proposed slots |
| `work` | `*Tensor` | scratch for intermediate terms |
| `gradient` | `*Tensor` | scratch for the clipped and penalized gradient |
| `muon_x` | `*Tensor` | shared 2D scratch shaped [M, N] for Muon orthogonalization, nil for non-Muon |
| `muon_y` | `*Tensor` | shared 2D scratch shaped [M, N] for Muon ping-pong orthogonalization, nil for non-Muon |
| `muon_a` | `*Tensor` | shared 2D scratch shaped [r, r] for Muon Gram matrix, nil for non-Muon |
| `muon_b` | `*Tensor` | shared 2D scratch shaped [r, r] for Muon polynomial term, nil for non-Muon |
| `group` | `Group` | optional override of method settings and scheduled rate |
| `next` | `*State` | next state in registration order |

### Update

```mach
pub tag Update: u8 {
    failed;
    skipped;
    applied;
}
```

outcome of a dynamically scaled optimizer step

| Case | Payload | |
| :--- | :--- | :--- |
| `failed` |  | invalid configuration or device error |
| `skipped` |  | non-finite proposal, no parameter or optimizer update |
| `applied` |  | update committed |

### Scaler

```mach
pub rec Scaler {
    scale:    f64;
    interval: usize;
    clean:    usize;
}
```

dynamic loss scale shared across training passes

| Field | Type | |
| :--- | :--- | :--- |
| `scale` | `f64` | seed to pass to autograd.backward_scaled for each microbatch |
| `interval` | `usize` | successful steps required to double the scale |
| `clean` | `usize` | consecutive successes since the last scale adjustment |

### Prepared

```mach
pub tag Prepared: u8 {
    failed;
    skipped;
    ready;
}
```

outcome of preparing an optimizer update without mutating parameters or optimizer state

| Case | Payload | |
| :--- | :--- | :--- |
| `failed` |  | invalid configuration, active checkout or device error |
| `skipped` |  | non-finite gradient norm or proposal, no parameter or optimizer update |
| `ready` |  | plan checked out and ready for commit or discard |

### Plan

```mach
pub rec Plan {
    owner: *Optimizer;
    token: u64;
    lr:    f64;
    scale: f64;
    bound: f64;
}
```

checked-out single-use optimizer update plan produced by prepare

| Field | Type | |
| :--- | :--- | :--- |
| `owner` | `*Optimizer` | optimizer that minted this plan |
| `token` | `u64` | nonzero unique token matching owner.plan_token while active |
| `lr` | `f64` | scheduled learning rate captured during prepare |
| `scale` | `f64` | gradient clip factor captured during prepare |
| `bound` | `f64` | candidate moment bound to store if commit succeeds |

## Functions

### parameter_method

```mach
pub fun parameter_method(o: *Optimizer, s: *State) Method
```

return the effective update rule for one parameter state

| Parameter | |
| :--- | :--- |
| `o` | optimizer owning the state |
| `s` | parameter state belonging to o |
| **returns** | group method when assigned, otherwise the optimizer default method |

### reset_proofs

```mach
pub fun reset_proofs(o: *Optimizer)
```

clear cached gradient norm and slot-version proofs across all parameter states

| Parameter | |
| :--- | :--- |
| `o` | optimizer whose proofs should be invalidated |

### assign

```mach
pub fun assign(o: *Optimizer, p: *Parameter, group: Group) u1
```

assign a group to one parameter without resetting its moments or step count

| Parameter | |
| :--- | :--- |
| `o` | optimizer owning the parameter state |
| `p` | registered parameter |
| `group` | update settings compatible with the parameter's current method |
| **returns** | one if the parameter and settings are compatible |

### sgd

```mach
pub fun sgd() Method
```

plain stochastic gradient descent

| Parameter | |
| :--- | :--- |
| **returns** | method without momentum or decay |

### momentum

```mach
pub fun momentum(momentum: f64) Method
```

heavy-ball momentum

| Parameter | |
| :--- | :--- |
| `momentum` | velocity decay in [0, 1) |
| **returns** | method without dampening or decay |

### adam

```mach
pub fun adam() Method
```

Adam with PyTorch's default hyperparameters

| Parameter | |
| :--- | :--- |
| **returns** | method with betas 0.9 and 0.999 and epsilon 1e-8 |

### adamw

```mach
pub fun adamw(decay: f64) Method
```

AdamW with PyTorch's default hyperparameters

| Parameter | |
| :--- | :--- |
| `decay` | decoupled weight decay, 0.01 in PyTorch |
| **returns** | method with betas 0.9 and 0.999 and epsilon 1e-8 |

### rmsprop

```mach
pub fun rmsprop() Method
```

RMSProp with PyTorch's default hyperparameters

| Parameter | |
| :--- | :--- |
| **returns** | method with alpha 0.99, epsilon 1e-8 and no momentum |

### muon

```mach
pub fun muon(decay: f64) Method
```

Muon with PyTorch's default hyperparameters

| Parameter | |
| :--- | :--- |
| `decay` | decoupled weight decay |
| **returns** | method with momentum 0.95, Nesterov enabled, epsilon 1e-7 and 5 Newton-Schulz steps |

### slots

```mach
pub fun slots(method: Method) usize
```

number of state tensors a method keeps per parameter

| Parameter | |
| :--- | :--- |
| `method` | update rule |
| **returns** | slot count, at most MAX_SLOTS |

### same_kind

```mach
pub fun same_kind(a: Method, b: Method) u1
```

whether two methods select the same update rule variant

| Parameter | |
| :--- | :--- |
| `a` | first method |
| `b` | second method |
| **returns** | one if both methods share the same tag case |

### valid_method

```mach
pub fun valid_method(method: Method) u1
```

whether a method holds finite, sound hyperparameters

| Parameter | |
| :--- | :--- |
| `method` | update rule to validate |
| **returns** | one if all hyperparameters are valid |

### init_with

```mach
pub fun init_with(
    o: *Optimizer,
    m: *Model,
    method: Method,
    rate: f64,
    choose: fun(ptr, *Parameter, *Group) u1,
    context: ptr) u1
```

allocate optimizer state with per-parameter group selection on the model's device

when choose is non-nil it is called once per trainable parameter with Group{method: method, factor: 1.0}
pre-filled. returning zero, an invalid method or a non-positive or non-finite factor fails and zeroes o.
half and bfloat weights use single precision masters and slots. only the accepted update is rounded
into the model. single and double parameters serve as their own masters

| Parameter | |
| :--- | :--- |
| `o` | uninitialized destination |
| `m` | model that outlives the optimizer |
| `method` | default update rule with sound hyperparameters |
| `rate` | positive finite base learning rate |
| `choose` | optional callback selecting each trainable parameter's group, or nil to leave all unassigned |
| `context` | opaque pointer forwarded to choose |
| **returns** | one on success, zero on invalid configuration or allocation failure |

### init

```mach
pub fun init(o: *Optimizer, m: *Model, method: Method, rate: f64) u1
```

allocate optimizer state on the model's device for the current parameters

half and bfloat weights use single precision masters and slots. only the accepted update is rounded
into the model. single and double parameters serve as their own masters

| Parameter | |
| :--- | :--- |
| `o` | uninitialized destination |
| `m` | model that outlives the optimizer |
| `method` | update rule with sound hyperparameters |
| `rate` | positive finite base learning rate |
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

### rate

```mach
pub fun rate(o: *Optimizer) f64
```

learning rate the next step applies

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |
| **returns** | base rate after warmup and schedule |

### current

```mach
pub fun current(s: *State) *Tensor
```

current unrounded parameter for an update or checkpoint. a weight load or explicit write supersedes the master

| Parameter | |
| :--- | :--- |
| `s` | optimizer state for one parameter |
| **returns** | borrowed tensor to read until the next update |

### step

```mach
pub fun step(o: *Optimizer) u1
```

apply updates to parameters that received gradients, or change nothing

with a clip the norm of the gradients is measured first and they are scaled as the rule reads them, as PyTorch's
clip_grad_norm_ before a step would, and a non-finite norm rejects the step. the stored gradients are not modified

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |
| **returns** | one on success, zero without changes on invalid configuration, a non-finite gradient norm or non-finite proposals |

### scaler

```mach
pub fun scaler() Scaler
```

start with a power of two representable in every floating point format

| Parameter | |
| :--- | :--- |
| **returns** | scaler with the default growth interval |

### scaler_valid

```mach
pub fun scaler_valid(s: *Scaler) u1
```

whether a loss scaler holds a sound scale, interval and clean counter

| Parameter | |
| :--- | :--- |
| `s` | loss scaler to inspect |
| **returns** | one if s is non-nil and all invariants hold |

### scaler_update

```mach
pub fun scaler_update(s: *Scaler, result: Update)
```

adjust a loss scaler from the outcome of an optimizer step

| Parameter | |
| :--- | :--- |
| `s` | dynamic loss scale, left unchanged if invalid |
| `result` | outcome of the step |

### scaled_step

```mach
pub fun scaled_step(o: *Optimizer, s: *Scaler) Update
```

commit a finite update or discard overflowing gradients and halve the next loss scale

use the same scale for every backward pass contributing to this update. successful steps
grow the scale up to the largest power of two representable in binary16

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |
| `s` | dynamic loss scale |
| **returns** | applied, skipped on overflow or failed without adjusting the scale |

### prepare

```mach
pub fun prepare(o: *Optimizer, plan: *Plan) Prepared
```

prepare an optimizer update and check out a single-use plan without mutating parameters, slots, steps or bound

on any non-ready outcome, plan is zeroed unless plan is already the active checkout of o.
transient backend errors inside prepare clear o.memory.failure before returning failed

| Parameter | |
| :--- | :--- |
| `o` | initialized optimizer |
| `plan` | destination receiving the checked-out plan on ready |
| **returns** | ready, skipped on non-finite norm or proposal, or failed on invalid state, active checkout or device error |

### discard

```mach
pub fun discard(o: *Optimizer, plan: *Plan) u1
```

release an active checked-out plan without changing parameters, slots, steps or bound

| Parameter | |
| :--- | :--- |
| `o` | optimizer that minted plan |
| `plan` | checked-out plan, zeroed only when it matches the active checkout |
| **returns** | one if plan matched and was released, zero without side effects otherwise |

### commit

```mach
pub fun commit(o: *Optimizer, plan: *Plan) u1
```

apply and consume an active checked-out plan

a matching plan is consumed even if a post-checkout check or device dispatch fails.
a non-matching plan leaves o and plan untouched

| Parameter | |
| :--- | :--- |
| `o` | optimizer that minted plan |
| `plan` | checked-out plan, zeroed only when it matches the active checkout |
| **returns** | one if the update completed, zero otherwise |

