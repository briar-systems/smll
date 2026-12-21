[smll_be_vk](README.md) / **device**

# smll_be_vk.device

independent Vulkan compute devices. serialize calls to each device and keep its loader alive

Source: [`src/device.mach`](../../src/device.mach)

| Functions | |
| :--- | :--- |
| [`driver`](#driver) | expose the Vulkan adapters accessible through the supplied loader |

---

## Functions

### driver

```mach
pub fun driver(loader: *vk.lib.vk.GetInstanceProcAddr) smll.backend.Driver
```

expose the Vulkan adapters accessible through the supplied loader

| Parameter | |
| :--- | :--- |
| `loader` | pointer to the platform vkGetInstanceProcAddr function value, valid through open |
| **returns** | driver producing independently owned compute devices storing binary32, binary16, bfloat16 and int32 |

