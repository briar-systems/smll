[smll](../../README.md) / [dist](../README.md) / [tcp](README.md) / **wire**

# smll.dist.tcp.wire

wire constants, frame codecs, context packing, and error mappings for smll.dist.tcp

Source: [`src/dist/tcp/wire.mach`](../../../../src/dist/tcp/wire.mach)

Uses types from [`smll.backend`](../../backend.md), [`smll.dist`](../../dist.md).

| Type | | |
| :--- | :--- | :--- |
| [`P2PHello`](#p2phello) | `rec` | decoded fields from a directed point-to-point hello wire frame |
| [`CollHello`](#collhello) | `rec` | decoded fields from a collective hello wire frame |

| Functions | |
| :--- | :--- |
| [`make_ctx`](#make_ctx) | pack an operation tag and index into an async completion context word |
| [`ctx_tag`](#ctx_tag) | extract the operation tag from an async completion context word |
| [`ctx_idx`](#ctx_idx) | extract the slot or peer index from an async completion context word |
| [`max_usize`](#max_usize) | return the larger of two usize values |
| [`checked_mul_usize`](#checked_mul_usize) | multiply two usize values with overflow checking |
| [`u64_fits_usize`](#u64_fits_usize) | return one when a u64 value fits within usize |
| [`all_zero`](#all_zero) | return one when all n bytes at src are zero |
| [`write_u16_le`](#write_u16_le) | write a u16 value in little-endian byte order |
| [`write_u64_le`](#write_u64_le) | write a u64 value in little-endian byte order |
| [`read_u16_le`](#read_u16_le) | read a u16 value in little-endian byte order |
| [`read_u64_le`](#read_u64_le) | read a u64 value in little-endian byte order |
| [`encode_boot_hello`](#encode_boot_hello) | encode a 24-byte bootstrap hello frame into dst |
| [`encode_boot_ctrl`](#encode_boot_ctrl) | encode a 16-byte bootstrap ack or ready frame into dst |
| [`decode_boot_env`](#decode_boot_env) | validate the 8-byte envelope of a bootstrap frame and extract its flag byte |
| [`status_for_error`](#status_for_error) | map a dist error to the bootstrap wire status byte sent to peers |
| [`err_is_ok`](#err_is_ok) | return one when a dist error is the ok case |
| [`record_boot_fault`](#record_boot_fault) | latch the first bootstrap fault error and reply status if none is recorded yet |
| [`record_coll_fault`](#record_coll_fault) | latch the first collective fault error if none is recorded yet |
| [`map_boot_status`](#map_boot_status) | map a bootstrap ack or ready status byte and world count to a dist error |
| [`map_io_err`](#map_io_err) | map an async completion I/O error to a dist error |
| [`map_submit_io_err`](#map_submit_io_err) | map an async submission I/O error to a dist error |
| [`map_connect_io_err`](#map_connect_io_err) | map an async connect completion I/O error to a dist error |
| [`dtype_to_wire`](#dtype_to_wire) | encode a backend dtype tag into its wire code |
| [`dtype_elem_size`](#dtype_elem_size) | return the element byte size for a wire dtype code |
| [`is_arith_dtype_code`](#is_arith_dtype_code) | return one when a wire dtype code supports arithmetic reduction |
| [`is_valid_op_code`](#is_valid_op_code) | return one when a collective operation code is valid |
| [`err_to_wire`](#err_to_wire) | encode a dist error tag into its wire error code |
| [`wire_to_err`](#wire_to_err) | decode a wire error code byte into a dist error value |
| [`is_local_err_code`](#is_local_err_code) | return one only for wire error codes permitted on local preflight rejection hellos |
| [`is_fatal_err_code`](#is_fatal_err_code) | return one only for wire error codes permitted on DEC_FAULT and ACK_FAULT frames |
| [`is_ack_up_err_code`](#is_ack_up_err_code) | return one only for wire error codes permitted on failed COLL_ACK_UP frames |
| [`decode_reduce_op`](#decode_reduce_op) | decode a reduction operator wire code into a dist ReduceOp tag |
| [`encode_coll_env`](#encode_coll_env) | encode the 16-byte envelope shared by all collective wire frames |
| [`decode_coll_env`](#decode_coll_env) | validate the 16-byte envelope of a collective wire frame and extract its flag byte |
| [`encode_coll_hello`](#encode_coll_hello) | encode a 40-byte collective hello frame into dst |
| [`decode_coll_hello`](#decode_coll_hello) | decode and strictly validate a 40-byte collective hello frame |
| [`encode_coll_ctrl`](#encode_coll_ctrl) | encode a 24-byte collective control frame (decision, ack_up, or ack_down) |
| [`encode_coll_data_hdr`](#encode_coll_data_hdr) | encode a 24-byte collective data header frame into dst |
| [`decode_coll_decision`](#decode_coll_decision) | decode and strictly validate a 24-byte collective decision frame |
| [`decode_coll_data_hdr`](#decode_coll_data_hdr) | decode and validate a 24-byte collective data header frame |
| [`decode_coll_ack_up`](#decode_coll_ack_up) | decode and strictly validate a 24-byte collective ack_up frame |
| [`decode_coll_ack_down`](#decode_coll_ack_down) | decode and strictly validate a 24-byte collective ack_down frame |
| [`unmap_v4`](#unmap_v4) | convert an IPv4-mapped IPv6 address (::ffff:a.b.c.d) to its plain IPv4 form |
| [`is_link_local_v6`](#is_link_local_v6) | return one when a is an IPv6 link-local unicast address (fe80::/10) |
| [`encode_p2p_addr_entry`](#encode_p2p_addr_entry) | encode an endpoint into a 24-byte wire IPv4 or IPv6 address entry with zeroed reserved bytes |
| [`decode_p2p_addr_entry`](#decode_p2p_addr_entry) | decode and strictly validate a 24-byte wire IPv4 or IPv6 endpoint entry |
| [`encode_boot_p2p_addr`](#encode_boot_p2p_addr) | encode a 40-byte bootstrap P2P address announcement frame into dst |
| [`decode_boot_p2p_addr`](#decode_boot_p2p_addr) | decode and strictly validate a 40-byte bootstrap P2P address announcement frame |
| [`encode_boot_p2p_table_hdr`](#encode_boot_p2p_table_hdr) | encode a 16-byte bootstrap P2P table header frame into dst |
| [`decode_boot_p2p_table_hdr`](#decode_boot_p2p_table_hdr) | decode and validate a 16-byte bootstrap P2P table header frame |
| [`encode_boot_p2p_done`](#encode_boot_p2p_done) | encode a 16-byte bootstrap P2P completion frame into dst |
| [`decode_boot_p2p_done`](#decode_boot_p2p_done) | decode and strictly validate a 16-byte bootstrap P2P completion frame |
| [`encode_p2p_link_hello`](#encode_p2p_link_hello) | encode a 32-byte P2P link hello frame into dst |
| [`decode_p2p_link_hello`](#decode_p2p_link_hello) | decode and strictly validate a 32-byte P2P link hello frame |
| [`encode_p2p_hello`](#encode_p2p_hello) | encode a 32-byte P2P transfer hello frame into dst |
| [`decode_p2p_hello`](#decode_p2p_hello) | decode and strictly validate a 32-byte P2P transfer hello frame |
| [`encode_p2p_data_hdr`](#encode_p2p_data_hdr) | encode a 24-byte P2P data header frame into dst |
| [`decode_p2p_data_hdr`](#decode_p2p_data_hdr) | decode and validate a 24-byte P2P data header frame |
| [`encode_p2p_ack`](#encode_p2p_ack) | encode a 24-byte P2P ack frame into dst |
| [`decode_p2p_ack`](#decode_p2p_ack) | decode and strictly validate a 24-byte P2P ack frame |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `MAX_USIZE` | `usize` | `~(0::usize)` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | maximum representable usize value |
| `MAX_PEER_COUNT` | `usize` | `(0x20000000 - 16) / 3` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | maximum peer count supported by the 3 * (world - 1) + 16 P2P+collective mesh slot sizing (stays below the Windows IOCP 0x20000000 power-of-2 rounding ceiling, \<= 0x3fffffff) |
| `LISTEN_BACKLOG` | `i32` | `128` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | listen backlog passed when binding rank 0's bootstrap listener |
| `NSEC_PER_SEC` | `i64` | `1000000000` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | nanoseconds in one second for monotonic instant validation |
| `CTX_TAG_SHIFT` | `usize` | `56` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` and `$mach.build.pointer_width == 8`; `28` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bit shift placing the operation tag in an async completion context word |
| `CTX_IDX_MASK` | `usize` | `0x00ffffffffffffff` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` and `$mach.build.pointer_width == 8`; `0x0fffffff` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bit mask extracting the slot or peer index from an async completion context word |
| `CTX_ACCEPT` | `usize` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for listener accept operations |
| `CTX_BOOT_READ` | `usize` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for bootstrap hello reads on accepted connections |
| `CTX_BOOT_WRITE` | `usize` | `3` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for bootstrap ack writes on accepted connections |
| `CTX_PEER_WRITE` | `usize` | `4` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for bootstrap ack and ready writes on admitted peers |
| `CTX_PEER_WATCH` | `usize` | `5` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for bootstrap readable liveness watches on admitted peers |
| `CTX_CLOSE` | `usize` | `6` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for async socket close operations |
| `CTX_CONNECT` | `usize` | `7` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for worker connect operations |
| `CTX_READ` | `usize` | `8` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for collective and worker bootstrap reads |
| `CTX_WRITE` | `usize` | `9` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for collective and worker bootstrap writes |
| `CTX_TIMER` | `usize` | `10` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for worker connect backoff timer operations |
| `CTX_SHUTDOWN` | `usize` | `11` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for collective fault write-side shutdown operations |
| `CTX_DRAIN` | `usize` | `12` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for collective fault bounded inbound drain reads |
| `CTX_BOOT_SHUTDOWN` | `usize` | `13` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for bootstrap fault write-side shutdown operations |
| `CTX_BOOT_DRAIN` | `usize` | `14` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | async context tag for bootstrap fault bounded inbound drain reads |
| `CTX_MAX_TAG` | `usize` | `CTX_BOOT_DRAIN` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | highest async completion context tag allocated by smll.dist.tcp |
| `BOOT_MAGIC_0` | `u8` | `'S'` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | first magic byte of TCP bootstrap and collective wire frames |
| `BOOT_MAGIC_1` | `u8` | `'M'` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | second magic byte of TCP bootstrap and collective wire frames |
| `BOOT_MAGIC_2` | `u8` | `'L'` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | third magic byte of TCP bootstrap and collective wire frames |
| `BOOT_MAGIC_3` | `u8` | `'T'` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | fourth magic byte of TCP bootstrap and collective wire frames |
| `BOOT_VERSION` | `u16` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire protocol version for TCP bootstrap and collective frames |
| `MSG_BOOT_HELLO` | `u8` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire message type for worker hello |
| `MSG_BOOT_ACK` | `u8` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire message type for coordinator ack |
| `MSG_BOOT_READY` | `u8` | `3` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire message type for coordinator ready |
| `BOOT_HELLO_LEN` | `usize` | `24` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a bootstrap hello frame |
| `BOOT_ACK_LEN` | `usize` | `16` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a bootstrap ack frame |
| `BOOT_READY_LEN` | `usize` | `16` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a bootstrap ready frame |
| `BOOT_OK` | `u8` | `0` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating success |
| `BOOT_BAD_PROTO` | `u8` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating malformed protocol framing |
| `BOOT_WORLD_MISMATCH` | `u8` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating a mismatched world size |
| `BOOT_INVALID_RANK` | `u8` | `3` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating an out-of-range rank |
| `BOOT_DUP_RANK` | `u8` | `4` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating a duplicate rank claim |
| `BOOT_PEER_LOST` | `u8` | `5` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating a dropped peer |
| `BOOT_ALLOCATION` | `u8` | `6` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating allocator exhaustion |
| `BOOT_INTERNAL` | `u8` | `7` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire status indicating an internal backend failure |
| `FAULT_REPLY_MS` | `u64` | `50` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | deadline cap in milliseconds for best-effort fault reply and half-close drain |
| `FAULT_DRAIN_MAX_BYTES` | `usize` | `65536` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | maximum inbound bytes drained after half-closing a faulted socket |
| `INIT_BACKOFF_MS` | `u64` | `10` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | initial worker connect retry backoff in milliseconds |
| `MAX_BACKOFF_MS` | `u64` | `100` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | maximum worker connect retry backoff in milliseconds |
| `DRAIN_BATCH` | `usize` | `16` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | completion batch size used in async wait and drain loops |
| `MSG_COLL_HELLO` | `u8` | `10` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | collective wire message type for worker hello |
| `MSG_COLL_DECISION` | `u8` | `11` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | collective wire message type for coordinator decision |
| `MSG_COLL_DATA` | `u8` | `12` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | collective wire message type for payload data header |
| `MSG_COLL_ACK_UP` | `u8` | `13` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | collective wire message type for worker commit ack up |
| `MSG_COLL_ACK_DOWN` | `u8` | `14` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | collective wire message type for coordinator commit ack down |
| `COLL_HELLO_LEN` | `usize` | `40` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a collective hello frame |
| `COLL_CTRL_LEN` | `usize` | `24` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a collective control frame (decision, ack_up, or ack_down) |
| `COLL_DATA_HDR_LEN` | `usize` | `24` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a collective data header frame |
| `DEC_PROCEED` | `u8` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | decision flag authorizing payload exchange |
| `DEC_REJECT` | `u8` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | decision flag indicating recoverable group rejection |
| `DEC_FAULT` | `u8` | `3` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | decision flag reporting a fatal collective fault |
| `ACK_COMMIT_OK` | `u8` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | ack_down flag committing the collective result |
| `ACK_FAULT` | `u8` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | ack_down flag reporting a fatal collective fault |
| `ERR_CODE_OK` | `u8` | `0` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for ok |
| `ERR_CODE_CONFIGURATION` | `u8` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for configuration errors |
| `ERR_CODE_SHAPE` | `u8` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for shape errors |
| `ERR_CODE_DTYPE` | `u8` | `3` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for dtype errors |
| `ERR_CODE_ALIAS` | `u8` | `4` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for alias errors |
| `ERR_CODE_DEVICE` | `u8` | `5` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for device errors |
| `ERR_CODE_PEER_REJECTED` | `u8` | `6` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for peer_rejected errors |
| `ERR_CODE_MISMATCH` | `u8` | `7` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for mismatch errors |
| `ERR_CODE_TIMEOUT` | `u8` | `8` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for timeout errors |
| `ERR_CODE_PEER_LOST` | `u8` | `9` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for peer_lost errors |
| `ERR_CODE_FAULTED` | `u8` | `10` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for faulted errors |
| `ERR_CODE_BACKEND` | `u8` | `11` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for backend errors |
| `ERR_CODE_ALLOCATION` | `u8` | `12` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire error code for allocation errors |
| `REDUCE_CHUNK_BYTES` | `usize` | `65536` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | chunk size in bytes used for staged reduction streaming |
| `MAX_IO_CHUNK_BYTES` | `usize` | `16 << 20` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | maximum byte count submitted in a single async read or write |
| `ADDR_FAMILY_V4` | `u8` | `4` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire address family byte for IPv4 P2P endpoint entries |
| `ADDR_FAMILY_V6` | `u8` | `6` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | wire address family byte for IPv6 P2P endpoint entries |
| `P2P_ADDR_ENTRY_LEN` | `usize` | `24` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a P2P endpoint address entry |
| `MSG_BOOT_P2P_ADDR` | `u8` | `4` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire message type announcing a rank's P2P listener endpoint |
| `BOOT_P2P_ADDR_LEN` | `usize` | `40` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a bootstrap P2P address announcement frame |
| `MSG_BOOT_P2P_TABLE` | `u8` | `5` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire message type starting the coordinator's P2P address table |
| `BOOT_P2P_TABLE_HDR_LEN` | `usize` | `16` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a bootstrap P2P address table header frame |
| `MSG_BOOT_P2P_DONE` | `u8` | `6` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | bootstrap wire message type reporting P2P mesh setup completion |
| `BOOT_P2P_DONE_LEN` | `usize` | `16` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a bootstrap P2P completion frame |
| `MSG_P2P_LINK_HELLO` | `u8` | `20` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | P2P wire message type authenticating a directed peer TCP link |
| `P2P_LINK_HELLO_LEN` | `usize` | `32` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a P2P link hello frame |
| `P2P_ROLE_SEND` | `u8` | `1` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | P2P hello role byte identifying the sending endpoint |
| `P2P_ROLE_RECV` | `u8` | `2` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | P2P hello role byte identifying the receiving endpoint |
| `MSG_P2P_HELLO` | `u8` | `21` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | P2P wire message type carrying per-transfer endpoint metadata |
| `P2P_HELLO_LEN` | `usize` | `32` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a P2P transfer hello frame |
| `MSG_P2P_DATA` | `u8` | `22` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | P2P wire message type introducing a raw tensor payload |
| `P2P_DATA_HDR_LEN` | `usize` | `24` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a P2P data header frame |
| `MSG_P2P_ACK` | `u8` | `23` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | P2P wire message type acknowledging receiver upload completion or failure |
| `P2P_ACK_LEN` | `usize` | `24` where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS` | encoded byte length of a P2P ack frame |

## Types

### P2PHello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec P2PHello {
    role:       u8;
    local_err:  u8;
    meta_valid: u1;
    dtype:      u8;
    count:      u64;
}
```

decoded fields from a directed point-to-point hello wire frame

| Field | Type | |
| :--- | :--- | :--- |
| `role` | `u8` | endpoint role byte (P2P_ROLE_SEND or P2P_ROLE_RECV) |
| `local_err` | `u8` | local wire error code when meta_valid is zero |
| `meta_valid` | `u1` | one when local preflight and device sync succeeded |
| `dtype` | `u8` | wire dtype code in 1..=7 when meta_valid is one |
| `count` | `u64` | tensor element count when meta_valid is one |

### CollHello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec CollHello {
    op:             u8;
    reduce_op:      u8;
    local_err:      u8;
    meta_valid:     u1;
    src_dtype:      u8;
    dst_dtype:      u8;
    root:           u64;
    per_rank_count: u64;
}
```

decoded fields from a collective hello wire frame

| Field | Type | |
| :--- | :--- | :--- |
| `op` | `u8` | collective operation code |
| `reduce_op` | `u8` | reduction operator code (zero for non-reducing ops) |
| `local_err` | `u8` | local wire error code when meta_valid is zero |
| `meta_valid` | `u1` | one when local preflight and staging succeeded |
| `src_dtype` | `u8` | wire dtype code of the source tensor |
| `dst_dtype` | `u8` | wire dtype code of the destination tensor |
| `root` | `u64` | broadcast root rank (zero for non-broadcast ops) |
| `per_rank_count` | `u64` | element count contributed per rank |

## Functions

### make_ctx

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun make_ctx(tag: usize, idx: usize) usize
```

pack an operation tag and index into an async completion context word

| Parameter | |
| :--- | :--- |
| `tag` | operation tag placed in the upper bits |
| `idx` | slot or peer index placed in the lower bits |
| **returns** | packed completion context word |

### ctx_tag

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun ctx_tag(ctx: usize) usize
```

extract the operation tag from an async completion context word

| Parameter | |
| :--- | :--- |
| `ctx` | packed completion context word |
| **returns** | operation tag |

### ctx_idx

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun ctx_idx(ctx: usize) usize
```

extract the slot or peer index from an async completion context word

| Parameter | |
| :--- | :--- |
| `ctx` | packed completion context word |
| **returns** | slot or peer index |

### max_usize

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun max_usize(a: usize, b: usize) usize
```

return the larger of two usize values

| Parameter | |
| :--- | :--- |
| `a` | first value |
| `b` | second value |
| **returns** | maximum of a and b |

### checked_mul_usize

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun checked_mul_usize(a: usize, b: usize, out: *usize) u1
```

multiply two usize values with overflow checking

| Parameter | |
| :--- | :--- |
| `a` | first factor |
| `b` | second factor |
| `out` | destination receiving a * b on success |
| **returns** | one if the product fits in usize, zero on overflow |

### u64_fits_usize

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun u64_fits_usize(v: u64) u1
```

return one when a u64 value fits within usize

| Parameter | |
| :--- | :--- |
| `v` | value to test |
| **returns** | one if v \<= MAX_USIZE, zero otherwise |

### all_zero

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun all_zero(src: *u8, n: usize) u1
```

return one when all n bytes at src are zero

| Parameter | |
| :--- | :--- |
| `src` | pointer to the first byte to inspect |
| `n` | number of bytes to inspect |
| **returns** | one if every byte is zero, zero otherwise |

### write_u16_le

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun write_u16_le(dst: *u8, v: u16)
```

write a u16 value in little-endian byte order

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least 2 bytes |
| `v` | value to encode |

### write_u64_le

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun write_u64_le(dst: *u8, v: u64)
```

write a u64 value in little-endian byte order

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least 8 bytes |
| `v` | value to encode |

### read_u16_le

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun read_u16_le(src: *u8) u16
```

read a u16 value in little-endian byte order

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least 2 bytes |
| **returns** | decoded u16 value |

### read_u64_le

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun read_u64_le(src: *u8) u64
```

read a u64 value in little-endian byte order

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least 8 bytes |
| **returns** | decoded u64 value |

### encode_boot_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_boot_hello(dst: *u8, world: u64, rank: u64)
```

encode a 24-byte bootstrap hello frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least BOOT_HELLO_LEN bytes |
| `world` | claimed group world size |
| `rank` | claimed worker rank |

### encode_boot_ctrl

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_boot_ctrl(dst: *u8, msg_type: u8, status: u8, world: u64)
```

encode a 16-byte bootstrap ack or ready frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least BOOT_ACK_LEN bytes |
| `msg_type` | MSG_BOOT_ACK or MSG_BOOT_READY |
| `status` | bootstrap status byte |
| `world` | coordinator world size |

### decode_boot_env

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_boot_env(src: *u8, expect_type: u8, out_flag: *u8) u1
```

validate the 8-byte envelope of a bootstrap frame and extract its flag byte

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least 8 bytes |
| `expect_type` | expected bootstrap message type byte |
| `out_flag` | destination receiving byte 7 on success |
| **returns** | one if magic, version, and type match; zero otherwise |

### status_for_error

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun status_for_error(e: smll.dist.Error) u8
```

map a dist error to the bootstrap wire status byte sent to peers

| Parameter | |
| :--- | :--- |
| `e` | dist error value |
| **returns** | corresponding BOOT_* status byte, or zero for ok and timeout |

### err_is_ok

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun err_is_ok(e: smll.dist.Error) u1
```

return one when a dist error is the ok case

| Parameter | |
| :--- | :--- |
| `e` | dist error value |
| **returns** | one if e is ok, zero otherwise |

### record_boot_fault

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun record_boot_fault(fault_err: *smll.dist.Error, fault_status: *u8, has_fault: *u1, err_val: smll.dist.Error, status: u8)
```

latch the first bootstrap fault error and reply status if none is recorded yet

| Parameter | |
| :--- | :--- |
| `fault_err` | destination receiving the first fault error |
| `fault_status` | destination receiving the first reply status byte |
| `has_fault` | flag set to one once a fault is recorded |
| `err_val` | candidate fault error |
| `status` | candidate bootstrap reply status byte |

### record_coll_fault

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun record_coll_fault(fault_err: *smll.dist.Error, has_fault: *u1, err_val: smll.dist.Error)
```

latch the first collective fault error if none is recorded yet

| Parameter | |
| :--- | :--- |
| `fault_err` | destination receiving the first fault error |
| `has_fault` | flag set to one once a fault is recorded |
| `err_val` | candidate fault error |

### map_boot_status

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun map_boot_status(status: u8, msg_world: u64, expect_world: u64) smll.dist.Error
```

map a bootstrap ack or ready status byte and world count to a dist error

| Parameter | |
| :--- | :--- |
| `status` | bootstrap wire status byte |
| `msg_world` | world size carried in the frame |
| `expect_world` | local expected world size |
| **returns** | ok when status is BOOT_OK and worlds match, or the mapped error |

### map_io_err

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun map_io_err(e: std.io.error.Error) smll.dist.Error
```

map an async completion I/O error to a dist error

| Parameter | |
| :--- | :--- |
| `e` | std I/O error from a completed async operation |
| **returns** | mapped dist error |

### map_submit_io_err

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun map_submit_io_err(e: std.io.error.Error) smll.dist.Error
```

map an async submission I/O error to a dist error

| Parameter | |
| :--- | :--- |
| `e` | std I/O error returned synchronously on submit |
| **returns** | mapped dist error |

### map_connect_io_err

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun map_connect_io_err(e: std.io.error.Error) smll.dist.Error
```

map an async connect completion I/O error to a dist error

| Parameter | |
| :--- | :--- |
| `e` | std I/O error from a failed connect completion |
| **returns** | mapped dist error |

### dtype_to_wire

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun dtype_to_wire(dt: smll.backend.DType) u8
```

encode a backend dtype tag into its wire code

| Parameter | |
| :--- | :--- |
| `dt` | backend dtype tag |
| **returns** | wire dtype code in 1..=7 |

### dtype_elem_size

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun dtype_elem_size(code: u8) usize
```

return the element byte size for a wire dtype code

| Parameter | |
| :--- | :--- |
| `code` | wire dtype code in 1..=7 |
| **returns** | byte width of one element, or zero for unknown codes |

### is_arith_dtype_code

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun is_arith_dtype_code(code: u8) u1
```

return one when a wire dtype code supports arithmetic reduction

| Parameter | |
| :--- | :--- |
| `code` | wire dtype code |
| **returns** | one for double, single, half, bfloat, or int32; zero otherwise |

### is_valid_op_code

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun is_valid_op_code(op: u8) u1
```

return one when a collective operation code is valid

| Parameter | |
| :--- | :--- |
| `op` | collective operation wire code |
| **returns** | one if op is within all_reduce..=broadcast, zero otherwise |

### err_to_wire

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun err_to_wire(e: smll.dist.Error) u8
```

encode a dist error tag into its wire error code

| Parameter | |
| :--- | :--- |
| `e` | dist error value |
| **returns** | corresponding ERR_CODE_* byte |

### wire_to_err

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun wire_to_err(code: u8, out: *smll.dist.Error) u1
```

decode a wire error code byte into a dist error value

| Parameter | |
| :--- | :--- |
| `code` | wire error code byte |
| `out` | destination receiving the decoded dist error on success |
| **returns** | one if code is a known ERR_CODE_*, zero otherwise |

### is_local_err_code

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun is_local_err_code(code: u8) u1
```

return one only for wire error codes permitted on local preflight rejection hellos

| Parameter | |
| :--- | :--- |
| `code` | wire error code byte |
| **returns** | one for configuration, shape, dtype, alias, device, backend, or allocation; zero otherwise |

### is_fatal_err_code

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun is_fatal_err_code(code: u8) u1
```

return one only for wire error codes permitted on DEC_FAULT and ACK_FAULT frames

| Parameter | |
| :--- | :--- |
| `code` | wire error code byte |
| **returns** | one for mismatch, timeout, peer_lost, backend, or allocation; zero otherwise |

### is_ack_up_err_code

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun is_ack_up_err_code(code: u8) u1
```

return one only for wire error codes permitted on failed COLL_ACK_UP frames

| Parameter | |
| :--- | :--- |
| `code` | wire error code byte |
| **returns** | one for timeout or backend; zero otherwise |

### decode_reduce_op

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_reduce_op(code: u8) smll.dist.ReduceOp
```

decode a reduction operator wire code into a dist ReduceOp tag

| Parameter | |
| :--- | :--- |
| `code` | reduction operator code |
| **returns** | corresponding ReduceOp tag, defaulting to sum |

### encode_coll_env

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_coll_env(dst: *u8, msg_type: u8, flag: u8, seq: u64)
```

encode the 16-byte envelope shared by all collective wire frames

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least 16 bytes |
| `msg_type` | collective message type byte |
| `flag` | message-specific flag byte |
| `seq` | collective sequence number |

### decode_coll_env

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_coll_env(src: *u8, expect_type: u8, expect_seq: u64, out_flag: *u8) u1
```

validate the 16-byte envelope of a collective wire frame and extract its flag byte

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least 16 bytes |
| `expect_type` | expected collective message type byte |
| `expect_seq` | expected collective sequence number |
| `out_flag` | destination receiving byte 7 on success |
| **returns** | one if magic, version, type, and sequence match; zero otherwise |

### encode_coll_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_coll_hello(
    dst: *u8,
    seq: u64,
    op: u8,
    rop: u8,
    meta_valid: u1,
    lerr: u8,
    sdt: u8,
    ddt: u8,
    root: u64,
    per_rank_count: u64,
)
```

encode a 40-byte collective hello frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least COLL_HELLO_LEN bytes |
| `seq` | collective sequence number |
| `op` | collective operation code |
| `rop` | reduction operator code |
| `meta_valid` | one when local preflight and staging succeeded |
| `lerr` | local wire error code when meta_valid is zero |
| `sdt` | source wire dtype code |
| `ddt` | destination wire dtype code |
| `root` | broadcast root rank |
| `per_rank_count` | element count contributed per rank |

### decode_coll_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_coll_hello(src: *u8, expect_seq: u64, world: usize, out: *CollHello) u1
```

decode and strictly validate a 40-byte collective hello frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least COLL_HELLO_LEN bytes |
| `expect_seq` | expected collective sequence number |
| `world` | local group world size |
| `out` | destination receiving validated hello fields on success |
| **returns** | one if valid, zero otherwise |

### encode_coll_ctrl

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_coll_ctrl(dst: *u8, msg_type: u8, flag: u8, seq: u64, err_code: u8)
```

encode a 24-byte collective control frame (decision, ack_up, or ack_down)

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least COLL_CTRL_LEN bytes |
| `msg_type` | collective control message type byte |
| `flag` | decision, write_ok, or ack_status flag byte |
| `seq` | collective sequence number |
| `err_code` | wire error code byte (zero for non-fault frames) |

### encode_coll_data_hdr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_coll_data_hdr(dst: *u8, seq: u64, payload_bytes: u64)
```

encode a 24-byte collective data header frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least COLL_DATA_HDR_LEN bytes |
| `seq` | collective sequence number |
| `payload_bytes` | byte length of the following payload |

### decode_coll_decision

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_coll_decision(src: *u8, expect_seq: u64, out_dec: *u8, out_err: *smll.dist.Error) u1
```

decode and strictly validate a 24-byte collective decision frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least COLL_CTRL_LEN bytes |
| `expect_seq` | expected collective sequence number |
| `out_dec` | destination receiving DEC_* flag on success |
| `out_err` | destination receiving ok or the decoded fatal error on success |
| **returns** | one if valid, zero otherwise |

### decode_coll_data_hdr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_coll_data_hdr(src: *u8, expect_seq: u64, expect_bytes: usize) u1
```

decode and validate a 24-byte collective data header frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least COLL_DATA_HDR_LEN bytes |
| `expect_seq` | expected collective sequence number |
| `expect_bytes` | exact expected payload length in bytes |
| **returns** | one if envelope, flags, and byte length match; zero otherwise |

### decode_coll_ack_up

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_coll_ack_up(src: *u8, expect_seq: u64, out_write_ok: *u8, out_err: *smll.dist.Error) u1
```

decode and strictly validate a 24-byte collective ack_up frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least COLL_CTRL_LEN bytes |
| `expect_seq` | expected collective sequence number |
| `out_write_ok` | destination receiving one on commit-ready or zero on worker fault |
| `out_err` | destination receiving ok or the decoded worker stage-4 error |
| **returns** | one if valid, zero otherwise |

### decode_coll_ack_down

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_coll_ack_down(src: *u8, expect_seq: u64, out_status: *u8, out_err: *smll.dist.Error) u1
```

decode and strictly validate a 24-byte collective ack_down frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least COLL_CTRL_LEN bytes |
| `expect_seq` | expected collective sequence number |
| `out_status` | destination receiving ACK_* status byte on success |
| `out_err` | destination receiving ok or the decoded fatal error on success |
| **returns** | one if valid, zero otherwise |

### unmap_v4

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun unmap_v4(a: std.net.ip.Addr) std.net.ip.Addr
```

convert an IPv4-mapped IPv6 address (::ffff:a.b.c.d) to its plain IPv4 form

| Parameter | |
| :--- | :--- |
| `a` | address to normalize |
| **returns** | plain IPv4 address when a is IPv4-mapped, otherwise a unchanged |

### is_link_local_v6

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun is_link_local_v6(a: std.net.ip.Addr) u1
```

return one when a is an IPv6 link-local unicast address (fe80::/10)

| Parameter | |
| :--- | :--- |
| `a` | address to inspect |
| **returns** | one if a is IPv6 in fe80::/10, zero otherwise |

### encode_p2p_addr_entry

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_p2p_addr_entry(dst: *u8, ep: std.net.ip.Endpoint)
```

encode an endpoint into a 24-byte wire IPv4 or IPv6 address entry with zeroed reserved bytes

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least P2P_ADDR_ENTRY_LEN bytes |
| `ep` | endpoint to encode (ep.addr must already be normalized via unmap_v4; IPv4-mapped IPv6 is rejected by decode_p2p_addr_entry; scope is host-local and never written on the wire) |

### decode_p2p_addr_entry

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_p2p_addr_entry(src: *u8, allow_unspecified: u1, out: *std.net.ip.Endpoint) u1
```

decode and strictly validate a 24-byte wire IPv4 or IPv6 endpoint entry

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least P2P_ADDR_ENTRY_LEN bytes |
| `allow_unspecified` | nonzero to accept 0.0.0.0 and ::, zero to reject them |
| `out` | destination endpoint written with scope zero on success |
| **returns** | one if valid, zero otherwise |

### encode_boot_p2p_addr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_boot_p2p_addr(dst: *u8, world: u64, ep: std.net.ip.Endpoint)
```

encode a 40-byte bootstrap P2P address announcement frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least BOOT_P2P_ADDR_LEN bytes |
| `world` | group world size |
| `ep` | announced P2P listener endpoint |

### decode_boot_p2p_addr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_boot_p2p_addr(src: *u8, expect_world: u64, out: *std.net.ip.Endpoint) u1
```

decode and strictly validate a 40-byte bootstrap P2P address announcement frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least BOOT_P2P_ADDR_LEN bytes |
| `expect_world` | local expected group world size |
| `out` | destination endpoint written with scope zero on success |
| **returns** | one if envelope, flags, world, and address entry are valid; zero otherwise |

### encode_boot_p2p_table_hdr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_boot_p2p_table_hdr(dst: *u8, world: u64)
```

encode a 16-byte bootstrap P2P table header frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least BOOT_P2P_TABLE_HDR_LEN bytes |
| `world` | group world size |

### decode_boot_p2p_table_hdr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_boot_p2p_table_hdr(src: *u8, expect_world: u64) u1
```

decode and validate a 16-byte bootstrap P2P table header frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least BOOT_P2P_TABLE_HDR_LEN bytes |
| `expect_world` | local expected group world size |
| **returns** | one if envelope, BOOT_OK flag, and world match; zero otherwise |

### encode_boot_p2p_done

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_boot_p2p_done(dst: *u8, status: u8, world: u64)
```

encode a 16-byte bootstrap P2P completion frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least BOOT_P2P_DONE_LEN bytes |
| `status` | bootstrap status byte in BOOT_OK..=BOOT_INTERNAL |
| `world` | group world size |

### decode_boot_p2p_done

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_boot_p2p_done(src: *u8, expect_world: u64, out_status: *u8) u1
```

decode and strictly validate a 16-byte bootstrap P2P completion frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least BOOT_P2P_DONE_LEN bytes |
| `expect_world` | local expected group world size |
| `out_status` | destination receiving validated BOOT_* status byte on success |
| **returns** | one if envelope, world, and status byte are valid; zero otherwise |

### encode_p2p_link_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_p2p_link_hello(dst: *u8, world: u64, src_rank: u64, dst_rank: u64)
```

encode a 32-byte P2P link hello frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least P2P_LINK_HELLO_LEN bytes |
| `world` | group world size |
| `src_rank` | connecting sender rank |
| `dst_rank` | target listener rank |

### decode_p2p_link_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_p2p_link_hello(src: *u8, expect_world: u64, expect_dst_rank: u64, out_src_rank: *u64) u1
```

decode and strictly validate a 32-byte P2P link hello frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least P2P_LINK_HELLO_LEN bytes |
| `expect_world` | local expected group world size |
| `expect_dst_rank` | local rank accepting the link |
| `out_src_rank` | destination receiving validated peer rank on success |
| **returns** | one if envelope, flags, world, dst_rank, and src_rank are valid; zero otherwise |

### encode_p2p_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_p2p_hello(dst: *u8, seq: u64, role: u8, meta_valid: u1, lerr: u8, dtype: u8, count: u64)
```

encode a 32-byte P2P transfer hello frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least P2P_HELLO_LEN bytes |
| `seq` | directed pair sequence number |
| `role` | P2P_ROLE_SEND or P2P_ROLE_RECV |
| `meta_valid` | one when local preflight and device sync succeeded |
| `lerr` | local wire error code when meta_valid is zero |
| `dtype` | wire dtype code in 1..=7 when meta_valid is one |
| `count` | tensor element count when meta_valid is one |

### decode_p2p_hello

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_p2p_hello(src: *u8, expect_seq: u64, expect_role: u8, out: *P2PHello) u1
```

decode and strictly validate a 32-byte P2P transfer hello frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least P2P_HELLO_LEN bytes |
| `expect_seq` | expected directed pair sequence number |
| `expect_role` | expected peer role (P2P_ROLE_SEND or P2P_ROLE_RECV) |
| `out` | destination receiving validated hello fields on success |
| **returns** | one if valid, zero otherwise |

### encode_p2p_data_hdr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_p2p_data_hdr(dst: *u8, seq: u64, payload_bytes: u64)
```

encode a 24-byte P2P data header frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least P2P_DATA_HDR_LEN bytes |
| `seq` | directed pair sequence number |
| `payload_bytes` | byte length of the following raw tensor payload |

### decode_p2p_data_hdr

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_p2p_data_hdr(src: *u8, expect_seq: u64, expect_bytes: u64) u1
```

decode and validate a 24-byte P2P data header frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least P2P_DATA_HDR_LEN bytes |
| `expect_seq` | expected directed pair sequence number |
| `expect_bytes` | exact expected payload length in bytes |
| **returns** | one if envelope, flags, and byte length match; zero otherwise |

### encode_p2p_ack

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun encode_p2p_ack(dst: *u8, seq: u64, write_ok: u1, err_code: u8)
```

encode a 24-byte P2P ack frame into dst

| Parameter | |
| :--- | :--- |
| `dst` | destination buffer of at least P2P_ACK_LEN bytes |
| `seq` | directed pair sequence number |
| `write_ok` | one on successful receiver upload and sync, zero on failure |
| `err_code` | ERR_CODE_OK when write_ok is one, or ERR_CODE_TIMEOUT/ERR_CODE_BACKEND when zero |

### decode_p2p_ack

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun decode_p2p_ack(src: *u8, expect_seq: u64, out_write_ok: *u1, out_err_code: *u8) u1
```

decode and strictly validate a 24-byte P2P ack frame

| Parameter | |
| :--- | :--- |
| `src` | source buffer of at least P2P_ACK_LEN bytes |
| `expect_seq` | expected directed pair sequence number |
| `out_write_ok` | destination receiving one on upload success or zero on failure |
| `out_err_code` | destination receiving ERR_CODE_OK or ERR_CODE_TIMEOUT/ERR_CODE_BACKEND |
| **returns** | one if valid, zero otherwise |

