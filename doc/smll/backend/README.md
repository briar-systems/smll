[smll](../README.md) / **backend**

# smll.backend

typed device interface. a backend owns its resources and the application selects devices explicitly

The directory's root module is [`smll.backend`](../backend.md).

| Module | |
| :--- | :--- |
| [`activation`](activation.md) | scalar factors shared by the host and shader implementations of transformer activations |
| [`conformance`](conformance.md) | checks that a device computes what smll.backend says, for the authors of backends |
| [`cpu`](cpu.md) | reference host device |
| [`packing`](packing.md) | storage layout of packed weights, shared by the packer and every backend |
| [`philox`](philox.md) | Philox4x32-10 counter-based pseudorandom generator shared between host and SPIR-V backends |
| [`profile`](profile.md) | aggregate device timing samples into per-(label, operation) rows and timeline totals |
| [`space`](space.md) | lower logical iteration spaces into the fixed-rank commands understood by devices |

| Directory | |
| :--- | :--- |
| [`cpu/`](cpu/README.md) | reference host device |

