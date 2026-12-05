//! ANE trunk engine: runs a dense-trellis projection on the Apple Neural Engine.
//!
//! ## Why there is no MLX op in here
//! `tensor/route.zig:side()` classifies every mlx-c call. A call carrying a **stream** inside a
//! forward is `leak` and refused (`.engine`'s stream belongs to the engine's own kernels). A call
//! **without** a stream follows its handles and is allowed. So this engine only ever uses streamless
//! calls — the `mlx_array_data_*` accessors and `mlx_array_new_data` — and does the dtype work on
//! the host. That is also why it never touches MLX's allocator mid-forward.
//!
//! Data path (row-major throughout — MIL `matmul` keeps MLX's layout, so there is no transpose):
//!   MLX [rows, in] dtype --data ptr + host cast--> IOSurface --> ANE matmul --> IOSurface
//!   --host cast--> mlx_array_new_data [rows, out]
//!
//! Weights: a bundle built by `tools/ane/build_trunk.py`, transposed to [in, out] (`/tmp/ane-trunk-mm`).
//! Enabled by `SUSHI_ANE_TRUNK=<bundle dir>`; every failure falls back to the GPU path.

const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");
const server_state = @import("../server_state.zig");

const c = struct {
    const Kernel = opaque {};
    extern fn ane_init() c_int;
    extern fn ane_compile(mil: [*]const u8, mil_len: usize, weights: ?[*]const u8, wlen: usize, n_in: c_int, in_sizes: [*]const usize, n_out: c_int, out_sizes: [*]const usize) ?*Kernel;
    extern fn ane_write_input(k: *Kernel, idx: c_int, data: *const anyopaque, bytes: usize) void;
    extern fn ane_read_output(k: *Kernel, idx: c_int, data: *anyopaque, bytes: usize) void;
    extern fn ane_eval(k: *Kernel) bool;
    extern fn ane_free(k: *Kernel) void;
};

pub const MIN_ROWS: usize = 256;

fn chk(rc: c_int) !void {
    if (rc != 0) return error.MlxFailed;
}

// ---- f16/bf16/f32 bit work (host) ----

inline fn bf16ToF16(bits: u16) u16 {
    const f: f32 = @bitCast(@as(u32, bits) << 16);
    return @bitCast(@as(f16, @floatCast(f)));
}

inline fn f32ToF16(f: f32) u16 {
    return @bitCast(@as(f16, @floatCast(f)));
}

const VLEN = 8;

fn bf16ToF16Slice(dst: []align(1) u16, src: []align(1) const u16) void {
    var i: usize = 0;
    while (i + VLEN <= src.len) : (i += VLEN) {
        const v: @Vector(VLEN, u16) = @as(*align(1) const @Vector(VLEN, u16), @ptrCast(src.ptr + i)).*;
        const wide: @Vector(VLEN, u32) = @as(@Vector(VLEN, u32), v) << @splat(16);
        const f: @Vector(VLEN, f32) = @bitCast(wide);
        const h: @Vector(VLEN, f16) = @floatCast(f);
        @as(*align(1) @Vector(VLEN, u16), @ptrCast(dst.ptr + i)).* = @bitCast(h);
    }
    while (i < src.len) : (i += 1) {
        const f: f32 = @bitCast(@as(u32, src[i]) << 16);
        dst[i] = @bitCast(@as(f16, @floatCast(f)));
    }
}

fn f16ToBf16Slice(dst: []align(1) u16, src: []align(1) const u16) void {
    var i: usize = 0;
    while (i + VLEN <= src.len) : (i += VLEN) {
        const v: @Vector(VLEN, u16) = @as(*align(1) const @Vector(VLEN, u16), @ptrCast(src.ptr + i)).*;
        const h: @Vector(VLEN, f16) = @bitCast(v);
        const f: @Vector(VLEN, f32) = @floatCast(h);
        const bits: @Vector(VLEN, u32) = @bitCast(f);
        @as(*align(1) @Vector(VLEN, u16), @ptrCast(dst.ptr + i)).* = @truncate(bits >> @splat(16));
    }
    while (i < src.len) : (i += 1) {
        const f: f32 = @floatCast(@as(f16, @bitCast(src[i])));
        dst[i] = @truncate(@as(u32, @bitCast(f)) >> 16);
    }
}

inline fn f16ToBf16(bits: u16) u16 {
    const f: f32 = @floatCast(@as(f16, @bitCast(bits)));
    return @truncate(@as(u32, @bitCast(f)) >> 16);
}

const Proj = struct {
    in: usize,
    out: usize,
    blob: []u8,
    kernels: std.AutoHashMap(usize, *c.Kernel),
};

const Slot = struct {
    buf: []u8,
    busy: bool = false,
};

const Engine = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    projs: std.AutoHashMap(u32, Proj),
    loaded: std.AutoHashMap(u32, void),
    pool: std.ArrayList(*Slot) = .empty,
    in_cache: []u8 = &.{},
    in_key: u64 = 0,
    in_elems: usize = 0,
    calls: u64 = 0,
    fallbacks: u64 = 0,
    t_in: i64 = 0,
    t_ane: i64 = 0,
    t_out: i64 = 0,
    probed: u8 = 0,
};

var g: ?*Engine = null;
var lock: std.atomic.Mutex = .unlocked;

const FIELDS = [_][]const u8{ "qkv", "z", "out", "q", "k", "v", "o", "idx_qk", "shared_gate", "shared_up", "shared_down" };

fn slotOf(field: []const u8) ?u8 {
    for (FIELDS, 0..) |f, i| if (std.mem.eql(u8, field, f)) return @intCast(i);
    return null;
}

fn hasSuffix(s: []const u8, suffix: []const u8) bool {
    return s.len >= suffix.len and std.mem.eql(u8, s[s.len - suffix.len ..], suffix);
}

fn canonical(bundle_name: []const u8) ?[]const u8 {
    const table = [_]struct { suffix: []const u8, field: []const u8 }{
        .{ .suffix = "linear_attn_in_proj_qkv", .field = "qkv" },
        .{ .suffix = "linear_attn_in_proj_z", .field = "z" },
        .{ .suffix = "linear_attn_out_proj", .field = "out" },
        .{ .suffix = "self_attn_indexer_index_qk_proj", .field = "idx_qk" },
        .{ .suffix = "self_attn_q_proj", .field = "q" },
        .{ .suffix = "self_attn_k_proj", .field = "k" },
        .{ .suffix = "self_attn_v_proj", .field = "v" },
        .{ .suffix = "self_attn_o_proj", .field = "o" },
        .{ .suffix = "mlp_shared_expert_gate_proj", .field = "shared_gate" },
        .{ .suffix = "mlp_shared_expert_up_proj", .field = "shared_up" },
        .{ .suffix = "mlp_shared_expert_down_proj", .field = "shared_down" },
    };
    for (table) |t| if (hasSuffix(bundle_name, t.suffix)) return t.field;
    return null;
}

pub fn configure(alloc: std.mem.Allocator, io: std.Io, dir: []const u8) void {
    if (g != null) return;
    const e = alloc.create(Engine) catch return;
    e.* = .{
        .alloc = alloc,
        .io = io,
        .dir = alloc.dupe(u8, dir) catch return,
        .projs = std.AutoHashMap(u32, Proj).init(alloc),
        .loaded = std.AutoHashMap(u32, void).init(alloc),
    };
    g = e;
    log.info("[ane] trunk engine configured: {s}\n", .{dir});
}

/// A free buffer of at least `size`, reused across calls (host copies only — MLX copies its own on
/// `mlx_array_new_data`, so nothing aliases a slot across calls).
fn acquire(e: *Engine, size: usize) !*Slot {
    for (e.pool.items) |slot| {
        if (!slot.busy and slot.buf.len >= size) {
            slot.busy = true;
            return slot;
        }
    }
    const n = (size + (1 << 20) - 1) & ~@as(usize, (1 << 20) - 1);
    const slot = try e.alloc.create(Slot);
    slot.* = .{ .buf = try e.alloc.alloc(u8, n), .busy = true };
    try e.pool.append(e.alloc, slot);
    return slot;
}

fn release(e: *Engine, slot: *Slot) void {
    _ = e;
    slot.busy = false;
}


fn milMatmul(alloc: std.mem.Allocator, rows: usize, in: usize, out: usize) ![]u8 {
    return std.fmt.allocPrint(alloc,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}, {{"coremltools-component-milinternal", ""}}, {{"coremltools-version", "9.0"}}}})]
        \\{{
        \\    func main<ios18>(tensor<fp16, [{d}, {d}]> x) {{
        \\        bool fa = const()[name = string("fa"), val = bool(false)];
        \\        bool fb = const()[name = string("fb"), val = bool(false)];
        \\        tensor<fp16, [{d}, {d}]> W = const()[name = string("W"), val = tensor<fp16, [{d}, {d}]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)))];
        \\        tensor<fp16, [{d}, {d}]> y = matmul(x = x, y = W, transpose_x = fa, transpose_y = fb)[name = string("mm")];
        \\    }} -> (y);
        \\}}
        \\
    , .{ rows, in, in, out, in, out, rows, out });
}

fn loadProj(e: *Engine, layer: u16, slot: u8) !?*Proj {
    const key: u32 = (@as(u32, layer) << 8) | slot;
    if (e.projs.getPtr(key)) |p| return p;
    if (e.loaded.contains(key)) return null;

    var path_buf: [512]u8 = undefined;
    const plan = try std.fmt.bufPrint(&path_buf, "{s}/L{d:0>2}/plan.txt", .{ e.dir, layer });
    const text = std.Io.Dir.cwd().readFileAlloc(e.io, plan, e.alloc, .limited(1 << 20)) catch {
        try e.loaded.put(key, {});
        return null;
    };
    defer e.alloc.free(text);

    const want = FIELDS[slot];
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const name = f.next() orelse continue;
        const in_s = f.next() orelse continue;
        const out_s = f.next() orelse continue;
        const wpath = f.next() orelse continue;
        if (!std.mem.eql(u8, canonical(name) orelse continue, want)) continue;
        const in_dim = try std.fmt.parseInt(usize, in_s, 10);
        const out_dim = try std.fmt.parseInt(usize, out_s, 10);
        const w = try std.Io.Dir.cwd().readFileAlloc(e.io, wpath, e.alloc, .limited(1 << 31));
        defer e.alloc.free(w);
        const blob = try e.alloc.alloc(u8, 64 + 64 + w.len);
        @memset(blob, 0);
        blob[0] = 1;
        blob[4] = 2;
        blob[64] = 0xEF;
        blob[65] = 0xBE;
        blob[66] = 0xAD;
        blob[67] = 0xDE;
        blob[68] = 1;
        std.mem.writeInt(u32, blob[72..76], @intCast(w.len), .little);
        std.mem.writeInt(u32, blob[80..84], 128, .little);
        @memcpy(blob[128..], w);
        try e.projs.put(key, .{ .in = in_dim, .out = out_dim, .blob = blob, .kernels = std.AutoHashMap(usize, *c.Kernel).init(e.alloc) });
        return e.projs.getPtr(key);
    }
    try e.loaded.put(key, {});
    return null;
}

fn kernelFor(e: *Engine, p: *Proj, rows: usize) !?*c.Kernel {
    if (p.kernels.get(rows)) |k| return k;
    const mil = try milMatmul(e.alloc, rows, p.in, p.out);
    defer e.alloc.free(mil);
    var in_sz = [1]usize{rows * p.in * 2};
    var out_sz = [1]usize{rows * p.out * 2};
    const k = c.ane_compile(mil.ptr, mil.len, p.blob.ptr, p.blob.len, 1, &in_sz, 1, &out_sz) orelse return null;
    try p.kernels.put(rows, k);
    return k;
}

/// Try to compute `x @ W` on the ANE. `null` = not applicable, use the GPU. Never surfaces an error.
pub fn take(s: mlx.mlx_stream, x: mlx.mlx_array, layer: u16, field: []const u8) !?mlx.mlx_array {
    _ = s;
    while (!lock.tryLock()) std.atomic.spinLoopHint();
    defer lock.unlock();
    return takeInner(x, layer, field) catch |e| blk: {
        if (g) |eng| {
            eng.fallbacks += 1;
            if (eng.fallbacks <= 8) log.info("[ane] fallback ({s}) L{d}/{s}\n", .{ @errorName(e), layer, field });
        }
        break :blk null;
    };
}

fn takeInner(x: mlx.mlx_array, layer: u16, field: []const u8) !?mlx.mlx_array {
    const e = g orelse return null;
    // The load swaps MLX's allocator for the model's whole life; the scheduler exists only once the
    // server serves, which is the one window this engine may act in.
    if (server_state.global_scheduler == null) return null;
    const slot = slotOf(field) orelse return null;
    const p = (try loadProj(e, layer, slot)) orelse return null;

    const shape = mlx.getShape(x);
    if (shape.len < 1) return null;
    const in_dim: usize = @intCast(shape[shape.len - 1]);
    if (in_dim != p.in) return null;
    var rows: usize = 1;
    for (shape[0 .. shape.len - 1]) |d| rows *= @intCast(d);
    if (rows < MIN_ROWS) return null;

    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16) return null;

    // ANE graphs are static-shape; pad the row count to a 128 grid. Row-major means the pad rows sit
    // at the tail, so the valid [rows, in] island is contiguous and the extra output is ignored.
    // A coarse ladder, not a 128 grid: one request's 2448 rows and another's 2452 must share a
    // compiled model or every new prompt storms the compiler (320 kernels a shape).
    const prows: usize = if (rows <= 512) 512 else if (rows <= 1024) 1024 else if (rows <= 2048) 2048 else if (rows <= 4096) 4096 else 8192;
    const k = (try kernelFor(e, p, prows)) orelse return null;

    if (e.probed == 0) {
        e.probed = 1;
        log.info("[ane] engaging: L{d}/{s} rows={d}->{d} in={d} out={d}\n", .{ layer, field, rows, prows, p.in, p.out });
    }

    const t0 = io_util.nowMsMonotonic(e.io);
    const elems = rows * p.in;
    const in_bytes = elems * 2;
    // qkv/z (and gate/up) are fed the same activation back to back: converting it once per layer
    // saves a device read and a full cast for every second projection.
    const key: u64 = @as(u64, @intCast(@intFromPtr(x.ctx))) ^ (@as(u64, layer) << 56);
    if (e.in_key != key or e.in_elems != elems) {
        if (e.in_cache.len < in_bytes) e.in_cache = try e.alloc.realloc(e.in_cache, in_bytes);
        const dst = std.mem.bytesAsSlice(u16, e.in_cache[0..in_bytes]);
        switch (dt) {
            .bfloat16 => {
                const src = mlx.mlx_array_data_bfloat16(x) orelse return null;
                bf16ToF16Slice(dst, src[0..elems]);
            },
            .float16 => {
                const src = mlx.mlx_array_data_float16(x) orelse return null;
                @memcpy(e.in_cache[0..in_bytes], std.mem.sliceAsBytes(src[0..elems]));
            },
            else => return null,
        }
        e.in_key = key;
        e.in_elems = elems;
    }
    const t1 = io_util.nowMsMonotonic(e.io);

    c.ane_write_input(k, 0, e.in_cache.ptr, in_bytes);
    if (!c.ane_eval(k)) {
        e.fallbacks += 1;
        return null;
    }
    const t2 = io_util.nowMsMonotonic(e.io);

    const oelems = rows * p.out;
    const out_bytes = oelems * 2;
    const slot_out = try acquire(e, out_bytes);
    defer release(e, slot_out);
    c.ane_read_output(k, 0, slot_out.buf.ptr, out_bytes);

    // Host cast back to the caller's dtype, then a plain array (streamless; MLX copies the bytes).
    const slot_res = try acquire(e, oelems * 2);
    defer release(e, slot_res);
    const sout = std.mem.bytesAsSlice(u16, slot_out.buf[0..out_bytes]);
    const sres = std.mem.bytesAsSlice(u16, slot_res.buf[0..out_bytes]);
    switch (dt) {
        .bfloat16 => f16ToBf16Slice(sres, sout),
        .float16 => @memcpy(sres, sout),
        else => return null,
    }

    var shp: [8]c_int = undefined;
    for (shape, 0..) |d, i| shp[i] = if (i == shape.len - 1) @intCast(p.out) else d;
    // MLX copies here. A managed-payload (zero-copy) hand-off was tried and is NOT usable in this
    // engine: the returned array is read by the engine's own kernels, and the hand-off broke request
    // handling outright (0-token replies). Keep the copy.
    const out = mlx.mlx_array_new_data(@ptrCast(slot_res.buf.ptr), &shp, @intCast(shape.len), dt);
    const t3 = io_util.nowMsMonotonic(e.io);

    e.t_in += t1 - t0;
    e.t_ane += t2 - t1;
    e.t_out += t3 - t2;
    e.calls += 1;
    if (e.calls == 1 or e.calls % 128 == 0) log.info("[ane] calls {d} fb {d} | host_in {d}ms ane {d}ms out {d}ms pool {d}\n", .{
        e.calls, e.fallbacks, e.t_in, e.t_ane, e.t_out, e.pool.items.len,
    });
    return out;
}
