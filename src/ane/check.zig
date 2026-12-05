//! `sushi ane-check`: exercise the Apple Neural Engine trunk runtime from inside the engine.
//!
//! Loads a bundle built by `tools/ane/build_trunk.py` (per-layer `plan.txt` + fp16 weights in ANE
//! conv layout), compiles one 1x1-conv program per projection, runs it, and scores it against the
//! engine's own trellis-decoded f32 twin when `<proj>.f32` sits beside the weight.
//!
//! This is the seam the prefill path will call: the same `ane_compile`/`ane_eval` pair, with the
//! bundle as the only new input.

const std = @import("std");
const log = @import("../log.zig");
const io_util = @import("../io_util.zig");

const c = struct {
    const Kernel = opaque {};
    extern fn ane_init() c_int;
    extern fn ane_compile(mil: [*]const u8, mil_len: usize, weights: ?[*]const u8, wlen: usize, n_in: c_int, in_sizes: [*]const usize, n_out: c_int, out_sizes: [*]const usize) ?*Kernel;
    extern fn ane_write_input(k: *Kernel, idx: c_int, data: *const anyopaque, bytes: usize) void;
    extern fn ane_read_output(k: *Kernel, idx: c_int, data: *anyopaque, bytes: usize) void;
    extern fn ane_eval(k: *Kernel) bool;
    extern fn ane_free(k: *Kernel) void;
};

const Proj = struct {
    name: []const u8,
    in: usize,
    out: usize,
    f16: []const u8,
    f32: []const u8,
};

const USAGE =
    \\usage: sushi ane-check --bundle <dir> [--layer <n>] [--rows <n>] [--proj <name>] [--verify] [--reps <n>]
    \\
    \\  <dir> is a bundle from tools/ane/build_trunk.py (L00/, L01/, ... each with plan.txt).
    \\  Compiles and runs each projection on the ANE and reports ms / GFLOP/s. --verify scores a
    \\  sample of the output against the engine's trellis-decoded f32 twin (<proj>.f32) when present.
    \\
;

fn milConv(alloc: std.mem.Allocator, in_dim: usize, out_dim: usize, rows: usize) ![]u8 {
    return std.fmt.allocPrint(alloc,
        \\program(1.3)
        \\[buildInfo = dict<string, string>({{{{"coremlc-component-MIL", "3510.2.1"}}, {{"coremlc-version", "3505.4.1"}}, {{"coremltools-component-milinternal", ""}}, {{"coremltools-version", "9.0"}}}})]
        \\{{
        \\    func main<ios18>(tensor<fp16, [1, {d}, 1, {d}]> x) {{
        \\        string pt = const()[name = string("pt"), val = string("valid")];
        \\        tensor<int32, [2]> st = const()[name = string("st"), val = tensor<int32, [2]>([1, 1])];
        \\        tensor<int32, [4]> pd = const()[name = string("pd"), val = tensor<int32, [4]>([0, 0, 0, 0])];
        \\        tensor<int32, [2]> dl = const()[name = string("dl"), val = tensor<int32, [2]>([1, 1])];
        \\        int32 gr = const()[name = string("gr"), val = int32(1)];
        \\        tensor<fp16, [{d}, {d}, 1, 1]> W = const()[name = string("W"), val = tensor<fp16, [{d}, {d}, 1, 1]>(BLOBFILE(path = string("@model_path/weights/weight.bin"), offset = uint64(64)))];
        \\        tensor<fp16, [1, {d}, 1, {d}]> y = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W, x = x)[name = string("conv")];
        \\    }} -> (y);
        \\}}
        \\
    , .{ in_dim, rows, out_dim, in_dim, out_dim, in_dim, out_dim, rows });
}

fn blobFor(alloc: std.mem.Allocator, weight: []const u8) ![]u8 {
    const total = 64 + 64 + weight.len;
    const blob = try alloc.alloc(u8, total);
    @memset(blob, 0);
    blob[0] = 1;
    blob[4] = 2;
    blob[64] = 0xEF;
    blob[65] = 0xBE;
    blob[66] = 0xAD;
    blob[67] = 0xDE;
    blob[68] = 1;
    std.mem.writeInt(u32, blob[72..76], @intCast(weight.len), .little);
    std.mem.writeInt(u32, blob[80..84], 128, .little);
    @memcpy(blob[128..], weight);
    return blob;
}

fn parsePlan(alloc: std.mem.Allocator, text: []const u8) ![]Proj {
    var out: std.ArrayList(Proj) = .empty;
    errdefer out.deinit(alloc);
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const name = f.next() orelse continue;
        const in_s = f.next() orelse continue;
        const out_s = f.next() orelse continue;
        const wpath = f.next() orelse continue;
        const f32p = f.next() orelse continue;
        const name_d = try alloc.dupe(u8, name);
        errdefer alloc.free(name_d);
        const f16_d = try alloc.dupe(u8, wpath);
        errdefer alloc.free(f16_d);
        const f32_d = try alloc.dupe(u8, f32p);
        errdefer alloc.free(f32_d);
        try out.append(alloc, .{
            .name = name_d,
            .in = try std.fmt.parseInt(usize, in_s, 10),
            .out = try std.fmt.parseInt(usize, out_s, 10),
            .f16 = f16_d,
            .f32 = f32_d,
        });
    }
    return out.toOwnedSlice(alloc);
}

pub fn run(alloc: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var bundle: []const u8 = "";
    var layer: usize = 0;
    var rows: usize = 4096;
    var only: ?[]const u8 = null;
    var verify = false;
    var reps: usize = 10;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bundle")) {
            i += 1;
            if (i >= args.len) return error.BadFlagValue;
            bundle = args[i];
        } else if (std.mem.eql(u8, a, "--layer")) {
            i += 1;
            if (i >= args.len) return error.BadFlagValue;
            layer = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--rows")) {
            i += 1;
            if (i >= args.len) return error.BadFlagValue;
            rows = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--proj")) {
            i += 1;
            if (i >= args.len) return error.BadFlagValue;
            only = args[i];
        } else if (std.mem.eql(u8, a, "--verify")) {
            verify = true;
        } else if (std.mem.eql(u8, a, "--reps")) {
            i += 1;
            if (i >= args.len) return error.BadFlagValue;
            reps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            log.info("{s}", .{USAGE});
            return;
        } else {
            log.err("ane-check: unknown flag {s}\n{s}\n", .{ a, USAGE });
            return error.BadFlagValue;
        }
    }
    if (bundle.len == 0) {
        log.err("{s}", .{USAGE});
        return error.MissingFlag;
    }
    if (c.ane_init() != 0) {
        log.err("ane-check: AppleNeuralEngine private framework unavailable\n", .{});
        return error.AneUnavailable;
    }

    var plan_buf: [512]u8 = undefined;
    const plan_path = try std.fmt.bufPrint(&plan_buf, "{s}/L{d:0>2}/plan.txt", .{ bundle, layer });
    const text = try std.Io.Dir.cwd().readFileAlloc(io, plan_path, alloc, .limited(1 << 20));
    defer alloc.free(text);
    const projs = try parsePlan(alloc, text);
    defer alloc.free(projs);

    var total_ms: f64 = 0;
    var total_flops: f64 = 0;
    for (projs) |p| {
        if (only) |o| if (!std.mem.eql(u8, o, p.name)) continue;
        const weight = try std.Io.Dir.cwd().readFileAlloc(io, p.f16, alloc, .limited(1 << 30));
        defer alloc.free(weight);
        const blob = try blobFor(alloc, weight);
        defer alloc.free(blob);
        const mil = try milConv(alloc, p.in, p.out, rows);
        defer alloc.free(mil);

        var in_sz = [1]usize{p.in * rows * 2};
        var out_sz = [1]usize{p.out * rows * 2};
        var sw = io_util.Stopwatch.init(io);
        const ker = c.ane_compile(mil.ptr, mil.len, blob.ptr, blob.len, 1, &in_sz, 1, &out_sz);
        const compile_ms = @as(f64, @floatFromInt(sw.read())) / 1e6;
        if (ker == null) {
            log.err("ane-check {s}: compile failed\n", .{p.name});
            continue;
        }
        defer c.ane_free(ker.?);

        const x = try alloc.alloc(u16, p.in * rows);
        defer alloc.free(x);
        for (x, 0..) |*v, idx| {
            const f: f32 = @sin(@as(f32, @floatFromInt(idx)) * 0.017) * 0.5;
            v.* = @bitCast(@as(f16, @floatCast(f)));
        }
        const y = try alloc.alloc(u16, p.out * rows);
        defer alloc.free(y);
        c.ane_write_input(ker.?, 0, x.ptr, in_sz[0]);
        var w: usize = 0;
        while (w < 5) : (w += 1) _ = c.ane_eval(ker.?);
        sw.reset();
        var ok = true;
        var rr: usize = 0;
        while (rr < reps) : (rr += 1) ok = c.ane_eval(ker.?) and ok;
        const eval_ms = @as(f64, @floatFromInt(sw.read())) / 1e6 / @as(f64, @floatFromInt(reps));
        if (!ok) {
            log.err("ane-check {s}: eval failed\n", .{p.name});
            continue;
        }
        c.ane_read_output(ker.?, 0, y.ptr, out_sz[0]);

        var err_ms: f64 = 0;
        if (verify) {
            const ref = std.Io.Dir.cwd().readFileAlloc(io, p.f32, alloc, .limited(1 << 31)) catch null;
            if (ref) |r| {
                defer alloc.free(r);
                const wf: [*]const f32 = @ptrCast(@alignCast(r.ptr));
                var sample: usize = 0;
                while (sample < rows) : (sample += 97) {
                    var o: usize = 0;
                    while (o < p.out) : (o += 1) {
                        var acc: f64 = 0;
                        var k: usize = 0;
                        while (k < p.in) : (k += 1) {
                            const xv: f32 = @floatCast(@as(f16, @bitCast(x[k * rows + sample])));
                            acc += @as(f64, wf[k * p.out + o]) * @as(f64, xv);
                        }
                        const got: f32 = @floatCast(@as(f16, @bitCast(y[o * rows + sample])));
                        const d = @abs(@as(f64, got) - acc);
                        if (d > err_ms) err_ms = d;
                    }
                }
            }
        }
        const flops = 2.0 * @as(f64, @floatFromInt(p.in * p.out * rows));
        total_ms += eval_ms;
        total_flops += flops;
        log.info("ane-check {s:44} in={d:5} out={d:6} rows={d:4} compile={d:4.0} ms  eval={d:7.3} ms  {d:6.0} GF/s  max|err|={d:.4}\n", .{
            p.name, p.in, p.out, rows, compile_ms, eval_ms, flops / eval_ms / 1e6, err_ms,
        });
    }
    log.info("ane-check layer L{d:0>2}: {d:.3} ms over all listed projections, {d:.0} GF/s\n", .{
        layer, total_ms, if (total_ms > 0) total_flops / total_ms / 1e6 else 0,
    });
}
