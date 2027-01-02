[smll](../README.md) / **dist**

# smll.dist

synchronous collective, gradient synchronization, consensus optimizer step, and directed point-to-point communication
contract over device-resident tensors. backend transports implement Group callbacks

groups are created by a transport (such as smll.dist.rendezvous.join), bound to one rank and one thread, and released
with dnit before the backing device or transport closes. all_reduce, all_gather, reduce_scatter, broadcast (with
explicit root), all_to_all, and all_to_all_v are synchronous collectives with ReduceOp.sum, ReduceOp.mean,
ReduceOp.min, and ReduceOp.max reductions;
sync_gradients coordinates manifest agreement, presence masking, and mean gradient reduction across model parameters;
step and scaled_step coordinate consensus optimizer steps returning StepOutcome (named by step_name);
send and recv are synchronous directed point-to-point transfers over raw byte-preserving tensors with peer-pair
sequence spaces disjoint from Group.seq; fatal errors latch faulted and leave the group permanently unusable

The directory's root module is [`smll.dist`](../dist.md).

| Module | |
| :--- | :--- |
| [`common`](common.md) | shared internal transport helpers used by smll.dist.rendezvous and smll.dist.tcp |
| [`rendezvous`](rendezvous.md) | in-process host-staged rendezvous transport implementing smll.dist collective and directed point-to-point groups |
| [`tcp`](tcp.md) | loopback and TCP socket bootstrap, collective, and directed point-to-point transport for smll.dist groups |

| Directory | |
| :--- | :--- |
| [`tcp/`](tcp/README.md) | loopback and TCP socket bootstrap, collective, and directed point-to-point transport for smll.dist groups |

