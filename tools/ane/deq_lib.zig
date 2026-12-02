//! C-ABI trellis decoder: EXL3/STQ `decodeDense`, exactly as `src/exl3/linear.zig:406`
//! does it, minus the allocator (the only allocation is one 128-float column, now a
//! stack buffer). Python drives this so the pack format lives in the engine, not a
//! second implementation.
//!
//!   W^T[i][out] = diag(suh) H M H diag(svh)   (native `x @ W^T` layout, [in][out])

const std = @import("std");
const exl3 = @import("exl3");

export fn ane_decode_dense(
    words: [*]const u16,
    suh: [*]const u16,
    svh: [*]const u16,
    in: usize,
    out: usize,
    n: u32,
    dst: [*]f32,
) c_int {
    if (in % 16 != 0 or out % 16 != 0 or n < 16 or n > 128) return -1;
    const d = dst[0 .. in * out];
    const words_s = words[0 .. (in / 16) * (out / 16) * n];
    const suh_s = suh[0..in];
    const svh_s = svh[0..out];

    // trunk_quant: stq, spec1 codebook, window 15, table spec1-w15.
    const dec = exl3.Decode.tabled(.spec1, .w15);

    var tile: [exl3.TILE_VALUES]u16 = undefined;
    const ot = out / 16;
    for (0..in / 16) |tk| for (0..ot) |tn| {
        exl3.decodeTile(words_s[(tk * ot + tn) * n ..][0..n], .{ .n = n }, dec, &tile);
        for (0..16) |r| for (0..16) |c| {
            d[(tk * 16 + r) * out + tn * 16 + c] = exl3.f16BitsToF32(tile[r * 16 + c]);
        };
    };

    var col: [exl3.HAD_DIM]f32 = undefined;
    var b: usize = 0;
    while (b < in) : (b += exl3.HAD_DIM) for (0..out) |j| {
        for (&col, 0..) |*v, i| v.* = d[(b + i) * out + j];
        exl3.hadamard128(&col);
        for (col, 0..) |v, i| d[(b + i) * out + j] = v;
    };

    for (0..in) |i| {
        const row = d[i * out ..][0..out];
        var o: usize = 0;
        while (o < out) : (o += exl3.HAD_DIM) exl3.hadamard128(row[o..][0..exl3.HAD_DIM]);
        const su = exl3.f16BitsToF32(suh_s[i]);
        for (row, svh_s) |*v, sv| v.* *= su * exl3.f16BitsToF32(sv);
    }
    return 0;
}
