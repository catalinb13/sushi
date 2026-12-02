//! ane-trunk converter: EXL3/STQ trellis -> dense fp16 in ANE conv layout.
//!
//! Fidelity by construction: `decodeDense` below is a verbatim copy of
//! `src/exl3/linear.zig:406` (the engine's own dense twin), so the weights this
//! tool emits are bit-identical to what the GPU kernels compute with.
//!
//!   deq <trellis.u16> <suh.u16> <svh.u16> <out.f32> <out.ane.f16> <in> <out> <n>
//!
//! out.f32 is the native `W^T` [in][out] the kernels apply (`x @ W^T`);
//! out.ane.f16 is the ANE weight `W` [out][in] that a 1x1 conv multiplies
//! `[1,in,1,S]` activations by.

const std = @import("std");
const exl3 = @import("exl3");

/// Copy of `src/exl3/linear.zig` `decodeDense` (unchanged math).
fn decodeDense(
    alloc: std.mem.Allocator,
    words: []const u16,
    suh: []const u16,
    svh: []const u16,
    in: usize,
    out: usize,
    n: u32,
    dec: exl3.Decode,
    dst: []f32,
) !void {
    if (dst.len != in * out or words.len != (in / 16) * (out / 16) * n) return error.BadExl3Shape;
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    const ot = out / 16;
    for (0..in / 16) |tk| for (0..ot) |tn| {
        exl3.decodeTile(words[(tk * ot + tn) * n ..][0..n], .{ .n = n }, dec, &tile);
        for (0..16) |r| for (0..16) |c| {
            dst[(tk * 16 + r) * out + tn * 16 + c] = exl3.f16BitsToF32(tile[r * 16 + c]);
        };
    };
    const col = try alloc.alloc(f32, exl3.HAD_DIM);
    defer alloc.free(col);
    var b: usize = 0;
    while (b < in) : (b += exl3.HAD_DIM) for (0..out) |j| {
        for (col, 0..) |*v, i| v.* = dst[(b + i) * out + j];
        exl3.hadamard128(col[0..exl3.HAD_DIM]);
        for (col, 0..) |v, i| dst[(b + i) * out + j] = v;
    };
    for (0..in) |i| {
        const row = dst[i * out ..][0..out];
        var o: usize = 0;
        while (o < out) : (o += exl3.HAD_DIM) exl3.hadamard128(row[o..][0..exl3.HAD_DIM]);
        const su = exl3.f16BitsToF32(suh[i]);
        for (row, svh) |*v, sv| v.* *= su * exl3.f16BitsToF32(sv);
    }
}

fn readAll(alloc: std.mem.Allocator, path: []const u8, comptime T: type) ![]T {
    const f = try std.fs.cwd().openFile(path, .{});
    defer f.close();
    const bytes = try f.readToEndAlloc(alloc, 4 << 30);
    defer alloc.free(bytes);
    const out = try alloc.alloc(T, bytes.len / @sizeOf(T));
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. out.len * @sizeOf(T)]);
    return out;
}

pub fn main() !void {
    const alloc = std.heap.page_allocator;

    const args = try std.process.argsAlloc(alloc);
    defer std.process.argsFree(alloc, args);
    if (args.len != 9) {
        std.debug.print("usage: deq <trellis> <suh> <svh> <out.f32> <out.ane.f16> <in> <out> <n>\n", .{});
        return error.BadArgs;
    }
    const in = try std.fmt.parseInt(usize, args[6], 10);
    const out = try std.fmt.parseInt(usize, args[7], 10);
    const n = try std.fmt.parseInt(u32, args[8], 10);

    const words = try readAll(alloc, args[1], u16);
    const suh = try readAll(alloc, args[2], u16);
    const svh = try readAll(alloc, args[3], u16);

    // trunk_quant: format stq, codebook spec1, window 15, table spec1-w15.
    const dec = exl3.Decode.tabled(.spec1, .w15);

    const dense = try alloc.alloc(f32, in * out);
    const t0 = std.time.milliTimestamp();
    try decodeDense(alloc, words, suh, svh, in, out, n, dec, dense);
    const t1 = std.time.milliTimestamp();

    {
        const f = try std.fs.cwd().createFile(args[4], .{});
        defer f.close();
        try f.writeAll(std.mem.sliceAsBytes(dense));
    }
    {
        // ANE layout: W[out][in] = dense[in][out] transposed, fp16.
        const f = try std.fs.cwd().createFile(args[5], .{});
        defer f.close();
        const buf = try alloc.alloc(u16, in * out);
        defer alloc.free(buf);
        for (0..in) |i| {
            for (0..out) |o| buf[o * in + i] = exl3.f32ToF16Bits(dense[i * out + o]);
        }
        try f.writeAll(std.mem.sliceAsBytes(buf));
    }

    var sum: f64 = 0;
    var sq: f64 = 0;
    for (dense) |v| {
        sum += v;
        sq += @as(f64, v) * v;
    }
    const mean = sum / @as(f64, @floatFromInt(dense.len));
    const varr = sq / @as(f64, @floatFromInt(dense.len)) - mean * mean;
    std.debug.print("decoded {d}x{d} n={d}: {d} ms  mean {e:.4}  std {e:.4}\n", .{ in, out, n, t1 - t0, mean, @sqrt(varr) });
}
