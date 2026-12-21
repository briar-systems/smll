# smll_be_vk

Version 0.1.0.

| Artifact | Kind | Entry |
| :--- | :--- | :--- |
| `compute` | `module` | [`smll_be_vk.compute`](compute.md) |
| `smll_be_vk` | `static` | [`smll_be_vk.device`](device.md) |

| Module | |
| :--- | :--- |
| [`compute`](compute.md) | strided device kernels over rank-four output spaces sharing one descriptor layout |
| [`device`](device.md) | independent Vulkan compute devices |
| [`layout`](layout.md) | shared host and SPIR-V command encoding |
| [`region`](region.md) | free space of one memory block, kept as address-ordered runs that merge as regions return |

Depends on `std`, `smll`, `vk`, `shader`.
