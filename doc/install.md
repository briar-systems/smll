# Use SMLL in your project

[SMLL](../README.md) · [Devices](devices.md)

## CPU

From an empty directory, with Mach 8.24.10 or newer in the 8 series:

```sh
mach init app
cd app
mach dep add . smll --git https://github.com/briar-systems/smll
```

`mach dep add` declares the newest release, pins it and pins the `math` and `json` libraries SMLL uses. Copy the [XOR source](../demo/xor/src/main.mach) over `src/bin/main.mach` for a first program, then run `mach build .` and `mach run .`.

## Vulkan

The Vulkan backend is a package of its own, [smll-be-vulkan](https://github.com/briar-systems/smll-be-vulkan). Add it beside SMLL in a project that should run on a GPU:

```sh
mach dep add . smll_be_vk --git https://github.com/briar-systems/smll-be-vulkan
```

The program links the system's Vulkan loader, which takes a few more lines in `mach.toml`. [The backend's README](https://github.com/briar-systems/smll-be-vulkan#use-it) lists them. [The Vulkan demo](../demo/vulkan) is a complete example.
