# Use SMLL in your project

[SMLL](../README.md) · [Devices](devices.md)

## CPU

From an empty directory, with Mach 8.20.0 or newer in the 8 series:

```sh
mach init app
cd app
mach dep add . smll --git https://github.com/briar-systems/smll
```

`mach dep add` declares the newest release, pins it and pins the `math` and `json` libraries SMLL uses. Copy the [XOR source](../demo/xor/src/main.mach) over `src/bin/main.mach` for a first program, then run `mach build .` and `mach run .`.

## Vulkan

The Vulkan backend is a second Mach project in the SMLL repository. A git dependency selects the project at a repository's root, so the backend is declared as a path into the copy of SMLL that the first command fetched:

```sh
mach dep add . smll_be_vk --path dep/smll/backends/vulkan
```

This also pins the Vulkan bindings and the shader library. The backend always matches the SMLL release beside it, and `mach dep update . smll` moves both.

The program links the system's Vulkan loader. Make three changes to `mach.toml`:

1. Add `env = "gnu"` to `[target.linux-x86_64]` and `[target.linux-aarch64]`, which lets a Linux target link system libraries.
2. Add `link = ["vulkan-linux", "vulkan-windows", "vulkan-darwin"]` to your `[artifact.app]` table.
3. Copy the three `[link.vulkan-*]` tables from [the Vulkan demo's manifest](../demo/vulkan/mach.toml).

[The demo's source](../demo/vulkan/src/main.mach) shows the `vkGetInstanceProcAddr` declaration and how to open a device. On Linux a program that links system libraries starts no CPU worker threads until it installs a host-thread backend, as [Devices](devices.md#devices) explains.
