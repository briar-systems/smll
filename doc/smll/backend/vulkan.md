[smll](../README.md) / [backend](README.md) / **vulkan**

# smll.backend.vulkan

synchronous binary32 matrix products on a dedicated Vulkan compute queue

mach-vk uses process-wide dispatch. keep one device alive and serialize calls.

Source: [`src/backend/vulkan.mach`](../../../src/backend/vulkan.mach)

Uses types from [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Device`](#device) | `rec` | owned Vulkan resources |

| Functions | |
| :--- | :--- |
| [`dnit`](#dnit) | release the device after its last dispatch |
| [`init`](#init) | create an independent Vulkan 1.1 compute queue and pipeline |
| [`kernel`](#kernel) | select synchronous GPU products on a single-precision tape |

---

## Types

### Device

```mach
pub rec Device {
    instance:    vk.lib.vk.Instance;
    physical:    vk.lib.vk.PhysicalDevice;
    device:      vk.lib.vk.Device;
    queue:       vk.lib.vk.Queue;
    limits:      vk.lib.vk.PhysicalDeviceLimits;
    set_layout:  vk.lib.vk.DescriptorSetLayout;
    layout:      vk.lib.vk.PipelineLayout;
    pipeline:    vk.lib.vk.Pipeline;
    descriptors: vk.lib.vk.DescriptorPool;
    set:         vk.lib.vk.DescriptorSet;
    pool:        vk.lib.vk.CommandPool;
    cmd:         vk.lib.vk.CommandBuffer;
    workspace:   Workspace;
}
```

owned Vulkan resources. keep this record at a stable address until dnit

| Field | Type | |
| :--- | :--- | :--- |
| `instance` | `vk.lib.vk.Instance` | loader instance |
| `physical` | `vk.lib.vk.PhysicalDevice` | adapter selected at initialization |
| `device` | `vk.lib.vk.Device` | logical device |
| `queue` | `vk.lib.vk.Queue` | exclusive compute queue |
| `limits` | `vk.lib.vk.PhysicalDeviceLimits` | adapter limits for buffer size and dispatch |
| `set_layout` | `vk.lib.vk.DescriptorSetLayout` | single storage binding |
| `layout` | `vk.lib.vk.PipelineLayout` | compute pipeline interface |
| `pipeline` | `vk.lib.vk.Pipeline` | compiled product shader |
| `descriptors` | `vk.lib.vk.DescriptorPool` | pool owning the descriptor set |
| `set` | `vk.lib.vk.DescriptorSet` | current workspace binding |
| `pool` | `vk.lib.vk.CommandPool` | pool owning the command buffer |
| `cmd` | `vk.lib.vk.CommandBuffer` | reusable command buffer |
| `workspace` | `Workspace` | mapped storage reused across calls |

## Functions

### dnit

```mach
pub fun dnit(d: *Device)
```

release the device after its last dispatch

| Parameter | |
| :--- | :--- |
| `d` | initialized device |

### init

```mach
pub fun init(d: *Device, loader: vk.lib.vk.GetInstanceProcAddr, index: u32) u1
```

create an independent Vulkan 1.1 compute queue and pipeline

| Parameter | |
| :--- | :--- |
| `d` | uninitialized destination |
| `loader` | platform vkGetInstanceProcAddr |
| `index` | zero-based physical device index |
| **returns** | one on success, zero with all partial allocations released on failure |

### kernel

```mach
pub fun kernel(d: *Device) smll.tensor.Kernel
```

select synchronous GPU products on a single-precision tape

| Parameter | |
| :--- | :--- |
| `d` | initialized device that outlives all calls |
| **returns** | kernel for the tape, reporting a backend error for unsupported products |

