[smll](../README.md) / **dist**

# smll.dist

synchronous collective communication contract over device-resident tensors. backend transports implement Group callbacks

groups are created by a transport (such as smll.dist.rendezvous.join), bound to one rank and one thread, and released
with dnit before the backing device or transport closes. all_reduce is synchronous and supports ReduceOp.sum and
ReduceOp.mean over transport-validated tensors; fatal errors latch faulted and leave the group permanently unusable

The directory's root module is [`smll.dist`](../dist.md).

| Module | |
| :--- | :--- |
| [`rendezvous`](rendezvous.md) | in-process host-staged rendezvous transport implementing smll.dist collective groups across threads |

