[smll](../README.md) / [models](README.md) / **prefix**

# smll.models.prefix

sequences of tokens in whole blocks, in a tree where they share what they begin with. it knows only the tokens, and
whoever owns the blocks keeps their keys and values

Source: [`src/models/prefix.mach`](../../../src/models/prefix.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Node`](#node) | `rec` | one block of a sequence, in memory of its owner |
| [`Tree`](#tree) | `rec` | the blocks of any number of sequences |

| Functions | |
| :--- | :--- |
| [`after`](#after) | the block of the tree that continues another with some tokens |
| [`find`](#find) | follow a sequence through the tree |
| [`touch`](#touch) | make the path down to a block the newest, its first block last |
| [`insert`](#insert) | add a block the tree does not have, as used just before the one it continues |
| [`idle`](#idle) | the block to give up first |
| [`remove`](#remove) | take a block out of the tree, leaving its memory to the owner |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `BLOCK` | `usize` | `16` | tokens of a block |

## Types

### Node

```mach
pub rec Node {
    parent: *Node;
    first:  *Node;
    next:   *Node;
    older:  *Node;
    newer:  *Node;
    users:  usize;
    ids:    [BLOCK]usize;
}
```

one block of a sequence, in memory of its owner

| Field | Type | |
| :--- | :--- | :--- |
| `parent` | `*Node` | block before it, nil at the start of a sequence |
| `first` | `*Node` | first of the blocks that continue it |
| `next` | `*Node` | another block that continues the same parent |
| `older` | `*Node` | block used just before it |
| `newer` | `*Node` | block used just after it |
| `users` | `usize` | sequences that hold it now, which its owner counts |
| `ids` | `[BLOCK]usize` | its tokens |

### Tree

```mach
pub rec Tree {
    root:   *Node;
    oldest: *Node;
    newest: *Node;
}
```

the blocks of any number of sequences

every use counts for a whole path from its last block up to its first, so a parent is always newer than its children and the oldest block has none. that also holds for the oldest block without users, as whoever holds a block holds those before it

| Field | Type | |
| :--- | :--- | :--- |
| `root` | `*Node` | first of the blocks that start a sequence |
| `oldest` | `*Node` | block unused for longest |
| `newest` | `*Node` | block used last |

## Functions

### after

```mach
pub fun after(t: *Tree, last: *Node, ids: *usize) *Node
```

the block of the tree that continues another with some tokens

| Parameter | |
| :--- | :--- |
| `t` | tree |
| `last` | block before it, nil for the start of a sequence |
| `ids` | BLOCK tokens |
| **returns** | the block, or nil |

### find

```mach
pub fun find(t: *Tree, ids: *usize, count: usize, blocks: *usize) *Node
```

follow a sequence through the tree

| Parameter | |
| :--- | :--- |
| `t` | tree |
| `ids` | sequence |
| `count` | its tokens |
| `blocks` | receives how many of its whole blocks the tree has |
| **returns** | last of those, or nil |

### touch

```mach
pub fun touch(t: *Tree, last: *Node)
```

make the path down to a block the newest, its first block last

| Parameter | |
| :--- | :--- |
| `t` | tree |
| `last` | last block of the path, nil for an empty one |

### insert

```mach
pub fun insert(t: *Tree, n: *Node, last: *Node, ids: *usize)
```

add a block the tree does not have, as used just before the one it continues

| Parameter | |
| :--- | :--- |
| `t` | tree |
| `n` | memory of the block, without users, which stays where it is until remove |
| `last` | block before it, nil for the start of a sequence |
| `ids` | BLOCK tokens |

### idle

```mach
pub fun idle(t: *Tree) *Node
```

the block to give up first

| Parameter | |
| :--- | :--- |
| `t` | tree |
| **returns** | the one without users that is unused for longest, which nothing continues, or nil |

### remove

```mach
pub fun remove(t: *Tree, n: *Node)
```

take a block out of the tree, leaving its memory to the owner

| Parameter | |
| :--- | :--- |
| `t` | tree |
| `n` | block that nothing continues, such as one from idle |

