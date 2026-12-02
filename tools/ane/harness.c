// ane-trunk executor: real pack weights -> ANE 1x1 conv programs.
//
//   harness single <plan> <proj> <S> <reps>   one projection, numeric check
//   harness layer  <plan> <S> <reps>          the fused GDN pair of program A+B
//
// plan lines:  <name> <in> <out> <path.f16> <path.f32>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <mach/mach_time.h>
#include "ane_runtime.h"

static double now_ms(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e6;
}

typedef struct { char name[128]; int in, out; char f16[512], f32[512]; } Proj;
static Proj g_projs[64];
static int g_nprojs;

static int load_plan(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror("plan"); return -1; }
    char line[2048];
    while (fgets(line, sizeof line, f)) {
        Proj p;
        if (sscanf(line, "%127s %d %d %511s %511s", p.name, &p.in, &p.out, p.f16, p.f32) == 5)
            g_projs[g_nprojs++] = p;
    }
    fclose(f);
    return g_nprojs;
}

static Proj *find(const char *name) {
    for (int i = 0; i < g_nprojs; i++) if (!strcmp(g_projs[i].name, name)) return &g_projs[i];
    fprintf(stderr, "no projection %s\n", name); exit(2);
}

static void *slurp(const char *path, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    void *p = malloc(bytes);
    if (fread(p, 1, bytes, f) != bytes) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    return p;
}

// Build a weight blob for n convs, each [out,in,1,1] fp16, in order.
static uint8_t *blob_for(Proj **ps, int n, size_t *len) {
    size_t total = 64;
    for (int i = 0; i < n; i++) total += 64 + (size_t)ps[i]->in * ps[i]->out * 2;
    uint8_t *blob = calloc(1, total);
    blob[0] = 0x01; blob[4] = 0x02;
    size_t off = 64;
    for (int i = 0; i < n; i++) {
        size_t bytes = (size_t)ps[i]->in * ps[i]->out * 2;
        blob[off] = 0xEF; blob[off + 1] = 0xBE; blob[off + 2] = 0xAD; blob[off + 3] = 0xDE;
        blob[off + 4] = 0x01;
        uint32_t sz = (uint32_t)bytes, abs = (uint32_t)(off + 64);
        memcpy(blob + off + 8, &sz, 4);
        memcpy(blob + off + 16, &abs, 4);
        void *w = slurp(ps[i]->f16, bytes);
        memcpy(blob + off + 64, w, bytes);
        free(w);
        off += 64 + bytes;
    }
    *len = total;
    return blob;
}

// MIL: N independent convs from one input, each to its own output tensor.
static char *mil_multi(const char *fname, int in_dim, Proj **ps, int n, int S) {
    static char s[1 << 16];
    int k = snprintf(s, sizeof s, "%s", "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n");
    k += snprintf(s + k, sizeof s - k, "    func %s<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", fname, in_dim, S);
    k += snprintf(s + k, sizeof s - k, "%s",
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n");
    size_t off = 64;
    for (int i = 0; i < n; i++) {
        k += snprintf(s + k, sizeof s - k,
            "        tensor<fp16, [%d, %d, 1, 1]> W%d = const()[name = string(\"W%d\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
            "        tensor<fp16, [1, %d, 1, %d]> y%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W%d, x = x)[name = string(\"c%d\")];\n",
            ps[i]->out, ps[i]->in, i, i, ps[i]->out, ps[i]->in, off, ps[i]->out, S, i, i, i);
        off += 64 + (size_t)ps[i]->in * ps[i]->out * 2;
    }
    k += snprintf(s + k, sizeof s - k, "    } -> (");
    for (int i = 0; i < n; i++) k += snprintf(s + k, sizeof s - k, "%sy%d", i ? ", " : "", i);
    k += snprintf(s + k, sizeof s - k, ");\n}\n");
    return s;
}

static int run_single(const char *plan, const char *name, int S, int reps) {
    load_plan(plan);
    Proj *p = find(name);
    Proj *ps[1] = { p };
    size_t blen; uint8_t *blob = blob_for(ps, 1, &blen);
    char *mil = mil_multi("main", p->in, ps, 1, S);
    size_t inb = (size_t)p->in * S * 2, outb = (size_t)p->out * S * 2;
    double t0 = now_ms();
    ANEKernel *ker = ane_compile(mil, strlen(mil), blob, blen, 1, &inb, 1, &outb);
    double t1 = now_ms();
    if (!ker) { printf("COMPILE FAIL %s\n", name); return 1; }
    _Float16 *x = malloc(inb), *y = malloc(outb);
    for (size_t i = 0; i < (size_t)p->in * S; i++) x[i] = (_Float16)(sinf((float)i * 0.017f) * 0.5f);
    ane_write_input(ker, 0, x, inb);
    if (!ane_eval(ker)) { printf("EVAL FAIL %s\n", name); return 1; }
    ane_read_output(ker, 0, y, outb);

    // numeric check: compare against the native W^T [in][out] decoded by the engine
    float *wt = slurp(p->f32, (size_t)p->in * p->out * 4);
    double maxerr = 0, maxref = 0;
    for (int s = 0; s < S; s += 97) {
        for (int o = 0; o < p->out; o++) {
            double ref = 0;
            for (int i = 0; i < p->in; i++) ref += (double)wt[(size_t)i * p->out + o] * (float)x[(size_t)i * S + s];
            double got = (float)y[(size_t)o * S + s];
            double d = fabs(got - ref);
            if (d > maxerr) maxerr = d;
            if (fabs(ref) > maxref) maxref = fabs(ref);
        }
    }
    for (int i = 0; i < 5; i++) ane_eval(ker);
    double a = now_ms();
    for (int i = 0; i < reps; i++) ane_eval(ker);
    double b = now_ms();
    double per = (b - a) / reps;
    double flops = 2.0 * p->in * p->out * S;
    printf("%-42s in=%4d out=%5d S=%4d compile=%.0fms  %.3f ms/call  %.0f GF/s  max|err|=%.4f (ref~%.1f)\n",
           name, p->in, p->out, S, t1 - t0, per, flops / per / 1e6, maxerr, maxref);
    ane_free(ker);
    return 0;
}


// ---- fused layer mode ----
// Program A: trunk input -> qkv, z (2 convs, one dispatch)
// Program B: attn out -> o_proj  +  xnorm2 -> shared expert (gate->silu->up->mul->down)
static char *mil_layer_a(int in_dim, Proj *qkv, Proj *z, int S) {
    static char s[1 << 16];
    int k = snprintf(s, sizeof s, "%s", "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n");
    k += snprintf(s + k, sizeof s - k, "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", in_dim, S);
    k += snprintf(s + k, sizeof s - k, "%s",
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n");
    size_t off = 64;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wq = const()[name = string(\"Wq\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> qkv = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wq, x = x)[name = string(\"cq\")];\n",
        qkv->out, qkv->in, qkv->out, qkv->in, off, qkv->out, S);
    off += 64 + (size_t)qkv->in * qkv->out * 2;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wz = const()[name = string(\"Wz\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> zz = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wz, x = x)[name = string(\"cz\")];\n",
        z->out, z->in, z->out, z->in, off, z->out, S);
    k += snprintf(s + k, sizeof s - k, "    } -> (qkv, zz);\n}\n");
    return s;
}

static char *mil_layer_b(int attn_dim, int in_dim, Proj *o, Proj *gate, Proj *up, Proj *down, int S) {
    static char s[1 << 16];
    int k = snprintf(s, sizeof s, "%s", "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n");
    k += snprintf(s + k, sizeof s - k, "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> a, tensor<fp16, [1, %d, 1, %d]> x2) {\n", attn_dim, S, in_dim, S);
    k += snprintf(s + k, sizeof s - k, "%s",
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n");
    size_t off = 64;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wo = const()[name = string(\"Wo\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> oo = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wo, x = a)[name = string(\"co\")];\n",
        o->out, o->in, o->out, o->in, off, o->out, S);
    off += 64 + (size_t)o->in * o->out * 2;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wg = const()[name = string(\"Wg\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wg, x = x2)[name = string(\"cg\")];\n",
        gate->out, gate->in, gate->out, gate->in, off, gate->out, S);
    off += 64 + (size_t)gate->in * gate->out * 2;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [1, %d, 1, %d]> sig = sigmoid(x = h1)[name = string(\"sig\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> silu = mul(x = h1, y = sig)[name = string(\"silu\")];\n",
        gate->out, S, gate->out, S);
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wu = const()[name = string(\"Wu\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wu, x = x2)[name = string(\"cu\")];\n",
        up->out, up->in, up->out, up->in, off, up->out, S);
    off += 64 + (size_t)up->in * up->out * 2;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [1, %d, 1, %d]> gated = mul(x = silu, y = h3)[name = string(\"gm\")];\n"
        "        tensor<fp16, [%d, %d, 1, 1]> Wd = const()[name = string(\"Wd\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> sh = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wd, x = gated)[name = string(\"cd\")];\n",
        gate->out, S, down->out, down->in, down->out, down->in, off, down->out, S);
    k += snprintf(s + k, sizeof s - k, "    } -> (oo, sh);\n}\n");
    return s;
}

static double check_against_native(Proj *p, const float *wt, const _Float16 *x, const _Float16 *y, int S) {
    double maxerr = 0;
    for (int s = 0; s < S; s += 97) {
        for (int o = 0; o < p->out; o++) {
            double ref = 0;
            for (int i = 0; i < p->in; i++) ref += (double)wt[(size_t)i * p->out + o] * (float)x[(size_t)i * S + s];
            double d = fabs((double)(float)y[(size_t)o * S + s] - ref);
            if (d > maxerr) maxerr = d;
        }
    }
    return maxerr;
}


// Shared expert: gate -> SiLU -> up -> mul -> down, ONE input, ONE output.
static char *mil_shared_ffn(Proj *gate, Proj *up, Proj *down, int S) {
    static char s[1 << 16];
    int k = snprintf(s, sizeof s, "%s", "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n");
    k += snprintf(s + k, sizeof s - k, "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> x) {\n", gate->in, S);
    k += snprintf(s + k, sizeof s - k, "%s",
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n");
    size_t off = 64;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wg = const()[name = string(\"Wg\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> h1 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wg, x = x)[name = string(\"cg\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> sig = sigmoid(x = h1)[name = string(\"sig\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> silu = mul(x = h1, y = sig)[name = string(\"silu\")];\n",
        gate->out, gate->in, gate->out, gate->in, off, gate->out, S, gate->out, S, gate->out, S);
    off += 64 + (size_t)gate->in * gate->out * 2;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wu = const()[name = string(\"Wu\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> h3 = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wu, x = x)[name = string(\"cu\")];\n"
        "        tensor<fp16, [1, %d, 1, %d]> gated = mul(x = silu, y = h3)[name = string(\"gm\")];\n",
        up->out, up->in, up->out, up->in, off, up->out, S, gate->out, S);
    off += 64 + (size_t)up->in * up->out * 2;
    k += snprintf(s + k, sizeof s - k,
        "        tensor<fp16, [%d, %d, 1, 1]> Wd = const()[name = string(\"Wd\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
        "        tensor<fp16, [1, %d, 1, %d]> sh = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = Wd, x = gated)[name = string(\"cd\")];\n",
        down->out, down->in, down->out, down->in, off, down->out, S);
    k += snprintf(s + k, sizeof s - k, "    } -> (sh);\n}\n");
    return s;
}

static int run_layer(const char *plan, int S, int reps) {
    load_plan(plan);
    Proj *qkv = find("linear_attn_in_proj_qkv");
    Proj *z = find("linear_attn_in_proj_z");
    Proj *o = find("linear_attn_out_proj");
    Proj *g = find("mlp_shared_expert_gate_proj");
    Proj *u = find("mlp_shared_expert_up_proj");
    Proj *d = find("mlp_shared_expert_down_proj");

    Proj *pa[2] = { qkv, z };
    size_t blen_a; uint8_t *blob_a = blob_for(pa, 2, &blen_a);
    Proj *po[1] = { o };
    size_t blen_o; uint8_t *blob_o = blob_for(po, 1, &blen_o);
    Proj *ps4[3] = { g, u, d };
    size_t blen_s; uint8_t *blob_s = blob_for(ps4, 3, &blen_s);

    char *ma = mil_layer_a(qkv->in, qkv, z, S);
    char *m_sh = mil_shared_ffn(g, u, d, S);

    size_t xb = (size_t)qkv->in * S * 2, qkvb = (size_t)qkv->out * S * 2, zb = (size_t)z->out * S * 2;
    size_t ab = (size_t)o->in * S * 2, ob = (size_t)o->out * S * 2, shb = (size_t)d->out * S * 2;

    double t0 = now_ms();
    ANEKernel *ka = ane_compile(ma, strlen(ma), blob_a, blen_a, 1, &xb, 2, (size_t[]){ qkvb, zb });
    double t1 = now_ms();
    size_t ob_in = ab; ANEKernel *ko = ane_compile(mil_multi("main", o->in, (Proj *[]){ o }, 1, S),
        strlen(mil_multi("main", o->in, (Proj *[]){ o }, 1, S)), blob_o, blen_o, 1, &ob_in, 1, &ob);
    double t2 = now_ms();
    ANEKernel *ks = ane_compile(m_sh, strlen(m_sh), blob_s, blen_s, 1, &xb, 1, &shb);
    double t3 = now_ms();
    if (!ka || !ko || !ks) { printf("COMPILE FAIL ka=%p ko=%p ks=%p\n", (void *)ka, (void *)ko, (void *)ks); return 1; }
    printf("compile: A %.0f ms  o %.0f ms  shared %.0f ms   (S=%d)\n", t1 - t0, t2 - t1, t3 - t2, S);

    _Float16 *x = malloc(xb), *x2 = malloc(xb), *a = malloc(ab);
    _Float16 *qy = malloc(qkvb), *zy = malloc(zb), *oy = malloc(ob), *shy = malloc(shb);
    for (size_t i = 0; i < (size_t)qkv->in * S; i++) {
        x[i] = (_Float16)(sinf((float)i * 0.017f) * 0.5f);
        x2[i] = (_Float16)(cosf((float)i * 0.011f) * 0.5f);
    }
    for (size_t i = 0; i < (size_t)o->in * S; i++) a[i] = (_Float16)(sinf((float)i * 0.005f) * 0.3f);

    ane_write_input(ka, 0, x, xb);
    if (!ane_eval(ka)) { printf("EVAL A FAIL\n"); return 1; }
    ane_read_output(ka, 0, qy, qkvb);
    ane_read_output(ka, 1, zy, zb);
    ane_write_input(ko, 0, a, ab);
    if (!ane_eval(ko)) { printf("EVAL o FAIL\n"); return 1; }
    ane_read_output(ko, 0, oy, ob);
    ane_write_input(ks, 0, x2, xb);
    if (!ane_eval(ks)) { printf("EVAL shared FAIL\n"); return 1; }
    ane_read_output(ks, 0, shy, shb);

    float *wtq = slurp(qkv->f32, (size_t)qkv->in * qkv->out * 4);
    float *wto = slurp(o->f32, (size_t)o->in * o->out * 4);
    double e1 = check_against_native(qkv, wtq, x, qy, S);
    double e2 = check_against_native(o, wto, a, oy, S);

    // shared expert reference: down(silu(gate(x2)) * up(x2))
    float *wg = slurp(g->f32, (size_t)g->in * g->out * 4);
    float *wu = slurp(u->f32, (size_t)u->in * u->out * 4);
    float *wd = slurp(d->f32, (size_t)d->in * d->out * 4);
    double e3 = 0;
    for (int s2 = 0; s2 < S; s2 += 97) {
        float gated[640];
        for (int j = 0; j < g->out; j++) {
            double hg = 0, hu = 0;
            for (int i = 0; i < g->in; i++) {
                double xv = (float)x2[(size_t)i * S + s2];
                hg += (double)wg[(size_t)i * g->out + j] * xv;
                hu += (double)wu[(size_t)i * u->out + j] * xv;
            }
            double sg = 1.0 / (1.0 + exp(-hg));
            gated[j] = (float)(hg * sg * hu);
        }
        for (int o2 = 0; o2 < d->out; o2++) {
            double ref = 0;
            for (int i = 0; i < d->in; i++) ref += (double)wd[(size_t)i * d->out + o2] * gated[i];
            double dd = fabs((double)(float)shy[(size_t)o2 * S + s2] - ref);
            if (dd > e3) e3 = dd;
        }
    }
    printf("numeric: qkv %.4f  o_proj %.4f  shared %.4f\n", e1, e2, e3);

    for (int i = 0; i < 5; i++) { ane_eval(ka); ane_eval(ko); ane_eval(ks); }
    double ta = now_ms(); for (int i = 0; i < reps; i++) ane_eval(ka); double tb = now_ms();
    double tc = now_ms(); for (int i = 0; i < reps; i++) ane_eval(ko); double td = now_ms();
    double te = now_ms(); for (int i = 0; i < reps; i++) ane_eval(ks); double tf = now_ms();
    double per_a = (tb - ta) / reps, per_o = (td - tc) / reps, per_s = (tf - te) / reps;
    double fl_a = 2.0 * (double)qkv->in * qkv->out * S + 2.0 * (double)z->in * z->out * S;
    double fl_o = 2.0 * (double)o->in * o->out * S;
    double fl_s = 2.0 * (double)(g->in * g->out + u->in * u->out + d->in * d->out) * S;
    printf("A  qkv+z      : %.3f ms  %.0f GF/s\n", per_a, fl_a / per_a / 1e6);
    printf("B1 o_proj     : %.3f ms  %.0f GF/s\n", per_o, fl_o / per_o / 1e6);
    printf("B2 shared FFN : %.3f ms  %.0f GF/s\n", per_s, fl_s / per_s / 1e6);
    printf("LAYER TOTAL   : %.3f ms  %.0f GF/s   weights %.1f MB  -> 48 layers %.2f s @ %d rows\n",
           per_a + per_o + per_s, (fl_a + fl_o + fl_s) / (per_a + per_o + per_s) / 1e6,
           (blen_a + blen_o + blen_s) / 1e6, 48 * (per_a + per_o + per_s) / 1000.0, S);
    ane_free(ka); ane_free(ko); ane_free(ks);
    return 0;
}

// Split-K projection: two K halves of one weight, two inputs, one add, one dispatch.
static int run_splitk(const char *plan, const char *name, int S, int reps) {
    load_plan(plan);
    Proj *p = find(name);
    int k = p->in / 2;
    if (k % 128 != 0) { fprintf(stderr, "K half %d not a multiple of 128\n", k); return 2; }
    _Float16 *W = slurp(p->f16, (size_t)p->in * p->out * 2);
    size_t lo_bytes = (size_t)k * p->out * 2, total = 64 + 2 * (64 + lo_bytes);
    uint8_t *blob = calloc(1, total);
    blob[0] = 1; blob[4] = 2;
    for (int half = 0; half < 2; half++) {
        size_t off = 64 + half * (64 + lo_bytes);
        blob[off] = 0xEF; blob[off+1] = 0xBE; blob[off+2] = 0xAD; blob[off+3] = 0xDE; blob[off+4] = 1;
        uint32_t sz = (uint32_t)lo_bytes, abs = (uint32_t)(off + 64);
        memcpy(blob + off + 8, &sz, 4); memcpy(blob + off + 16, &abs, 4);
        // W is [out][in]; take columns [half*k, half*k+k)
        for (int o = 0; o < p->out; o++)
            memcpy(blob + off + 64 + (size_t)o * k * 2, W + (size_t)o * p->in + half * k, lo_bytes / p->out);
    }
    static char s[1 << 15];
    int n = snprintf(s, sizeof s, "%s",
        "program(1.3)\n[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n{\n");
    n += snprintf(s + n, sizeof s - n, "    func main<ios18>(tensor<fp16, [1, %d, 1, %d]> xa, tensor<fp16, [1, %d, 1, %d]> xb) {\n", k, S, k, S);
    n += snprintf(s + n, sizeof s - n, "%s",
        "        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        "        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        "        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        "        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n");
    size_t off = 64;
    for (int half = 0; half < 2; half++) {
        n += snprintf(s + n, sizeof s - n,
            "        tensor<fp16, [%d, %d, 1, 1]> W%d = const()[name = string(\"W%d\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n"
            "        tensor<fp16, [1, %d, 1, %d]> y%d = conv(dilations = dl, groups = gr, pad = pd, pad_type = pt, strides = st, weight = W%d, x = %s)[name = string(\"c%d\")];\n",
            p->out, k, half, half, p->out, k, off, p->out, S, half, half, half ? "xb" : "xa", half);
        off += 64 + lo_bytes;
    }
    n += snprintf(s + n, sizeof s - n,
        "        tensor<fp16, [1, %d, 1, %d]> y = add(x = y0, y = y1)[name = string(\"add\")];\n"
        "    } -> (y);\n}\n", p->out, S);

    size_t half_in = (size_t)k * S * 2, outb = (size_t)p->out * S * 2;
    size_t ins[2] = { half_in, half_in };
    ANEKernel *ker = ane_compile(s, strlen(s), blob, total, 2, ins, 1, &outb);
    if (!ker) { printf("SPLITK COMPILE FAIL %s\n", name); return 1; }
    _Float16 *x = malloc((size_t)p->in * S * 2), *y = malloc(outb);
    for (size_t i = 0; i < (size_t)p->in * S; i++) x[i] = (_Float16)(sinf((float)i * 0.017f) * 0.5f);
    ane_write_input(ker, 0, x, half_in);
    ane_write_input(ker, 1, x + half_in / 2, half_in);
    if (!ane_eval(ker)) { printf("SPLITK EVAL FAIL\n"); return 1; }
    ane_read_output(ker, 0, y, outb);
    float *wt = slurp(p->f32, (size_t)p->in * p->out * 4);
    double maxerr = 0;
    for (int s2 = 0; s2 < S; s2 += 97)
        for (int o = 0; o < p->out; o++) {
            double ref = 0;
            for (int i = 0; i < p->in; i++) ref += (double)wt[(size_t)i * p->out + o] * (float)x[(size_t)i * S + s2];
            double d = fabs((double)(float)y[(size_t)o * S + s2] - ref);
            if (d > maxerr) maxerr = d;
        }
    for (int i = 0; i < 5; i++) ane_eval(ker);
    double a = now_ms();
    for (int i = 0; i < reps; i++) ane_eval(ker);
    double b = now_ms();
    double per = (b - a) / reps, fl = 2.0 * p->in * p->out * S;
    printf("splitk %-28s in=%d out=%d S=%d  %.3f ms  %.0f GF/s  max|err|=%.4f\n",
           name, p->in, p->out, S, per, fl / per / 1e6, maxerr);
    ane_free(ker);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: harness single <plan> <proj> <S> <reps>\n");
        return 2;
    }
    if (ane_init() != 0) { fprintf(stderr, "ANE init failed\n"); return 1; }
    if (!strcmp(argv[1], "single")) return run_single(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    if (!strcmp(argv[1], "layer")) return run_layer(argv[2], atoi(argv[3]), atoi(argv[4]));
    if (!strcmp(argv[1], "splitk")) return run_splitk(argv[2], argv[3], atoi(argv[4]), atoi(argv[5]));
    fprintf(stderr, "unknown mode\n");
    return 2;
}
