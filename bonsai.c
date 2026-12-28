#include "bonsai.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum {
    BLOCK = 128, BLOCK_BYTES = 28, F32 = 0, PTQ1_0 = 143, STRING = 8,
    ARRAY = 9, I32 = 5, SCALARS = 13, HEADER = 24, WORD = 256, WIDTHS = 8,
    CONTEXT = 65536, READ = 512, WRITE = 128, CHUNK = 128, MAX_OPS = 1024,
    K_COUNT = 22, MARKS = 512
};

static const int32_t scalar_sz[SCALARS] = { 1,1,2,2,4,4,4,1,0,0,8,8,8 };

static const char * const k_names[K_COUNT] = {
    "k_embed", "k_gemv", "k_gemm", "k_f32_gemm",
    "k_had512", "k_had512_inv", "k_had_group",
    "k_norm_had", "k_add_norm_had",
    "k_rms_rows", "k_rms_rows_silu", "k_l2_rows",
    "k_gdn_gate", "k_gdn_conv", "k_gdn_scan",
    "k_split_qgate", "k_rope", "k_kv_append",
    "k_attn_dec", "k_attn_pre", "k_silu_mul", "k_quant"
};

struct Op {
    uint64_t woff, a, b, c, d, e;
    uint32_t p0, p1, p2, p3;
    float f0, f1;
    uint32_t kid, gx, gy, tx, shmem, barrier;
};

struct RunState { uint32_t pos, rows, gap, pad1; };

struct LayerDesc {
    uint64_t attn_norm, post_norm, up, gate, down;
    uint64_t qkv, z, out, beta, alpha, conv_w, dt, a, scan_norm;
    uint64_t q, k, v, q_norm, k_norm;
    uint64_t conv_s, state_s, keys_s, vals_s;
    uint32_t recurrent, pad;
};

struct ModelDesc {
    uint32_t layers, dim, ffn, heads, groups, head, rot, dstate;
    uint32_t scans, vheads, kernel_sz, grouped, key, value, conv, wide;
    uint32_t kv, vocab, had, pad;
    float rope_base, eps;
    uint64_t embed, output_norm;
    uint64_t signs_dim, signs_ffn, signs_val, signs_wide;
    uint64_t ids, logits;
    uint64_t x, normed, contrib, rotated, mixed, conv_out, z, o;
    uint64_t beta, alpha, gate, up, qfull, q, qgate, mix, ks, vs;
    uint64_t xq, xs, unembed;
};

struct table { const uint8_t ** key; int32_t * size, * val; uint32_t slots; };
struct pick  { float p; int32_t id; };
struct bytes { char * data; size_t len, cap; };
struct sequence { int32_t * ids; int32_t count, cap; };

struct pieces {
    uint8_t text[WORD * 2];
    int32_t at[WORD], size[WORD], count, used;
};

@interface Gpu : NSObject
@property (strong) id<MTLDevice> dev;
@property (strong) id<MTLCommandQueue> queue;
@property (strong) id<MTLComputePipelineState> encodePso;
@property (strong) NSArray<id<MTLComputePipelineState>> * kernels;
@property (strong) id<MTLBuffer> weights, mem, mdBuf, layersBuf;
@property (strong) id<MTLBuffer> decOps, preOps, runBuf, countBuf;
@property (strong) id<MTLBuffer> decPlan, prePlan;
@property (strong) id<MTLIndirectCommandBuffer> decIcb, preIcb;
@end
@implementation Gpu
@end

struct llm {
    const uint8_t * file, * infos, * data;
    size_t size;
    uint64_t n_tensors, gdn_begin, gdn_end, rng;
    int32_t alignment, interval, context, had, capacity, position, faults;
    int32_t gap, drafts, marked;
    int32_t marks[MARKS];
    int32_t widths[WIDTHS], n_widths, n_signs;
    float * signs;
    const uint8_t ** tok_text;
    int32_t * tok_size, * tok_type, * ids;
    struct table vocab_tbl, merge_tbl;
    struct ModelDesc md;
    struct LayerDesc * ldesc;
    uint32_t dec_ops, last_pre_rows;
    bool tensor;
    void * gpu;
    struct pick * picks;
    struct bytes fed;
    bool replying;
    float * logits;
};

static uint32_t le32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t le64(const uint8_t * p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static void say(const char * fmt, ...) {
    va_list a;
    va_start(a, fmt);
    vfprintf(stderr, fmt, a);
    va_end(a);
    fputc('\n', stderr);
}

static bool key_is(const uint8_t * k, uint64_t n, const char * s) {
    return n == strlen(s) && memcmp(k, s, (size_t)n) == 0;
}

static uint32_t hash(const uint8_t * k, int32_t n) {
    uint32_t h = 2166136261u;
    for (int32_t i = 0; i < n; i++) { h = (h ^ k[i]) * 16777619u; }
    return h;
}

static int32_t tbl_slot(const struct table * t, const uint8_t * k,
                        int32_t n) {
    uint32_t s = hash(k, n) % t->slots;
    while (t->key[s] &&
           (t->size[s] != n || memcmp(t->key[s], k, (size_t)n) != 0)) {
        s = (s + 1) % t->slots;
    }
    return (int32_t)s;
}

static int32_t tbl_find(const struct table * t, const uint8_t * k,
                        int32_t n) {
    const int32_t s = tbl_slot(t, k, n);
    return t->key[s] ? t->val[s] : -1;
}

static void tbl_put(struct table * t, const uint8_t * k, int32_t n,
                    int32_t v) {
    const int32_t s = tbl_slot(t, k, n);
    if (!t->key[s]) {
        t->key[s] = k;
        t->size[s] = n;
        t->val[s] = v;
    }
}

static bool tbl_open(struct table * t, uint64_t n) {
    uint32_t s = 1024;
    while (s < 2 * n + 2) { s *= 2; }
    t->key = calloc(s, sizeof *t->key);
    t->size = calloc(s, sizeof *t->size);
    t->val = calloc(s, sizeof *t->val);
    t->slots = s;
    return t->key && t->size && t->val;
}

static void tbl_close(struct table * t) {
    free(t->key);
    free(t->size);
    free(t->val);
}

static uint64_t scalar_size(uint32_t ty) {
    return ty < SCALARS ? (uint64_t)scalar_sz[ty] : 0;
}

static const uint8_t * skip_bytes(const uint8_t * p, const uint8_t * end,
                                  uint64_t n) {
    return n <= (uint64_t)(end - p) ? p + n : NULL;
}

static const uint8_t * skip_string(const uint8_t * p, const uint8_t * end) {
    const uint8_t * body = skip_bytes(p, end, 8);
    return body ? skip_bytes(body, end, le64(p)) : NULL;
}

static const uint8_t * skip_array(const uint8_t * p, const uint8_t * end) {
    const uint8_t * next = skip_bytes(p, end, 12);
    if (next) {
        const uint32_t ty = le32(p);
        const uint64_t count = le64(p + 4);
        const uint64_t sz = scalar_size(ty);
        if (sz > 0) {
            next = count <= (uint64_t)(end - next) / sz ? next + count * sz
                                                        : NULL;
        } else if (ty == STRING) {
            for (uint64_t i = 0; next && i < count; i++) {
                next = skip_string(next, end);
            }
        } else if (ty == ARRAY) {
            for (uint64_t i = 0; next && i < count; i++) {
                next = skip_array(next, end);
            }
        } else if (count > 0) {
            next = NULL;
        }
    }
    return next;
}

static const uint8_t * skip_val(const uint8_t * p, const uint8_t * end,
                                uint32_t ty) {
    const uint8_t * next = NULL;
    if (ty == STRING) {
        next = skip_string(p, end);
    } else if (ty == ARRAY) {
        next = skip_array(p, end);
    } else if (scalar_size(ty) > 0) {
        next = skip_bytes(p, end, scalar_size(ty));
    }
    return next;
}

static double read_num(const uint8_t * p, uint32_t ty) {
    uint64_t b = 0;
    float f = 0;
    double d = 0;
    memcpy(&b, p, (size_t)scalar_size(ty));
    memcpy(&f, &b, 4);
    memcpy(&d, &b, 8);
    return ty == 6 ? (double)f :
           ty == 12 ? d :
           ty == 5 ? (double)(int32_t)b :
           ty == 11 ? (double)(int64_t)b : (double)b;
}

static const float * signs_for(const struct llm * m, uint32_t w) {
    int32_t at = 0, i = 0;
    while (i < m->n_widths && ((uint32_t)m->widths[i] != w ||
                               at + m->widths[i] > m->n_signs)) {
        at += m->widths[i];
        i++;
    }
    return i < m->n_widths ? m->signs + at : NULL;
}

static uint64_t tensor_find(const struct llm * m, const char * name,
                            uint32_t ty, uint64_t in, uint64_t out) {
    const uint8_t * p = m->infos;
    uint64_t found = UINT64_MAX;
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        const uint64_t ks = le64(p);
        const uint8_t * k = p + 8;
        const uint32_t nd = le32(k + ks);
        const uint8_t * sh = k + ks + 4;
        const uint8_t * tail = sh + nd * 8;
        const bool shaped = le64(sh) == in &&
            (nd == 1 ? out == 0 : nd == 2 && le64(sh + 8) == out);
        if (shaped && le32(tail) == ty && key_is(k, ks, name)) {
            found = le64(tail + 4);
        }
        p = tail + 12;
    }
    return found;
}

static uint64_t tensor_off(struct llm * m, const char * fmt, uint32_t l,
                           uint32_t ty, uint64_t in, uint64_t out) {
    char name[96];
    snprintf(name, sizeof name, fmt, l);
    const uint64_t found = tensor_find(m, name, ty, in, out);
    const uint64_t start = (uint64_t)(m->data - m->file);
    const uint64_t cnt = in * (out ? out : 1);
    const uint64_t bytes = ty == F32 ? cnt * 4 : cnt / BLOCK * BLOCK_BYTES;
    const bool inside = found <= m->size && start <= m->size - found &&
                        bytes <= m->size - start - found;
    if (!inside) {
        say("bonsai: tensor %s missing", name);
        m->faults++;
    }
    return inside ? start + found : 0;
}

static uint64_t f32_off(struct llm * m, const char * fmt, uint32_t l,
                        uint64_t in, uint64_t out) {
    return tensor_off(m, fmt, l, F32, in, out);
}

static uint64_t ptq_off(struct llm * m, const char * fmt, uint32_t l,
                        uint64_t in, uint64_t out) {
    return tensor_off(m, fmt, l, PTQ1_0, in, out);
}

static uint64_t carve(uint64_t * at, uint64_t bytes) {
    const uint64_t o = *at;
    *at = (*at + bytes + 63) & ~(uint64_t)63;
    return o;
}

static uint64_t carve_rows(uint64_t * at, uint64_t width) {
    return carve(at, CHUNK * width * 4);
}

static id<MTLLibrary> lib_default(id<MTLDevice> dev) {
    id<MTLLibrary> lib = [dev newDefaultLibrary];
    return [lib newFunctionWithName:@"encode_pass"] ? lib : nil;
}

static id<MTLLibrary> lib_at(id<MTLDevice> dev, NSString * path,
                             NSError ** err) {
    id<MTLLibrary> lib = nil;
    if ([path.pathExtension isEqualToString:@"metal"]) {
        NSString * src = [NSString stringWithContentsOfFile:path
                          encoding:NSUTF8StringEncoding error:nil];
        if (src) {
            lib = [dev newLibraryWithSource:src options:nil error:err];
        }
    } else if ([[NSFileManager defaultManager] fileExistsAtPath:path]) {
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:err];
    }
    return lib;
}

static NSString * exe_dir(void) {
    char exe[4096];
    uint32_t sz = sizeof exe;
    NSString * path = _NSGetExecutablePath(exe, &sz) == 0 ? @(exe) : nil;
    return path ? [path stringByDeletingLastPathComponent] : @".";
}

static bool tensor_wanted(id<MTLDevice> dev, bool tensor) {
    bool wanted = false;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        wanted = tensor && [dev supportsFamily:MTLGPUFamilyApple10];
    }
    return wanted;
}

static id<MTLLibrary> lib_tensor(id<MTLDevice> dev) {
    NSError * err = nil;
    NSString * bundled = [[NSBundle mainBundle] pathForResource:@"bonsai4"
                                                        ofType:@"metallib"];
    NSArray<NSString *> * paths = @[
        bundled ? bundled : @"bonsai4.metallib",
        @"bonsai4.metallib",
        [exe_dir() stringByAppendingPathComponent:@"bonsai4.metallib"]
    ];
    id<MTLLibrary> lib = nil;
    for (NSUInteger i = 0; !lib && i < paths.count; i++) {
        lib = lib_at(dev, paths[i], &err);
    }
    if (!lib) {
        say("bonsai: no bonsai4.metallib, the simdgroup prefill runs");
    }
    return lib;
}

static id<MTLLibrary> load_lib(id<MTLDevice> dev, bool * tensor) {
    NSError * err = nil;
    NSString * dir = exe_dir();
    NSArray<NSString *> * paths = @[
        @"bonsai.metallib",
        [dir stringByAppendingPathComponent:@"bonsai.metallib"],
        @"bonsai.metal",
        [dir stringByAppendingPathComponent:@"bonsai.metal"]
    ];
    id<MTLLibrary> lib = tensor_wanted(dev, *tensor) ? lib_tensor(dev) : nil;
    *tensor = lib != nil;
    lib = lib ? lib : lib_default(dev);
    for (NSUInteger i = 0; !lib && i < paths.count; i++) {
        lib = lib_at(dev, paths[i], &err);
    }
    if (!lib && err) {
        say("bonsai: metal: %s", err.localizedDescription.UTF8String);
    }
    return lib;
}

static id<MTLBuffer> shared_buffer(id<MTLDevice> dev, uint64_t bytes) {
    return [dev newBufferWithLength:bytes
                options:MTLResourceStorageModeShared];
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            const char * name,
                                            bool indirect) {
    NSError * err = nil;
    MTLComputePipelineDescriptor * pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [lib newFunctionWithName:@(name)];
    pd.supportIndirectCommandBuffers = indirect;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithDescriptor:pd options:0
             reflection:nil error:&err];
    if (!pso) {
        say("bonsai: pso %s: %s", name, err.localizedDescription.UTF8String);
    }
    return pso;
}

static bool make_kernels(id<MTLDevice> dev, id<MTLLibrary> lib,
                         id<MTLComputePipelineState> __strong * pso) {
    uint32_t i = 0;
    while (i < K_COUNT && (pso[i] = make_pso(dev, lib, k_names[i], true))) {
        i++;
    }
    return i == K_COUNT;
}

static id<MTLIndirectCommandBuffer> make_icb(id<MTLDevice> dev) {
    MTLIndirectCommandBufferDescriptor * d =
        [MTLIndirectCommandBufferDescriptor new];
    d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
    d.inheritBuffers = NO;
    d.inheritPipelineState = NO;
    d.maxKernelBufferBindCount = 4;
    return [dev newIndirectCommandBufferWithDescriptor:d
                maxCommandCount:MAX_OPS options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_plan(id<MTLDevice> dev, id<MTLLibrary> lib,
                               id<MTLIndirectCommandBuffer> icb,
                               id<MTLComputePipelineState> __strong * pso) {
    id<MTLFunction> fn = [lib newFunctionWithName:@"encode_pass"];
    id<MTLArgumentEncoder> ae = [fn newArgumentEncoderWithBufferIndex:0];
    id<MTLBuffer> buf = shared_buffer(dev, ae.encodedLength);
    [ae setArgumentBuffer:buf offset:0];
    [ae setIndirectCommandBuffer:icb atIndex:0];
    for (uint32_t i = 0; i < K_COUNT; i++) {
        [ae setComputePipelineState:pso[i] atIndex:1 + i];
    }
    return buf;
}

static void gpu_encode(Gpu * g, id<MTLCommandBuffer> cb, id<MTLBuffer> plan,
                       id<MTLIndirectCommandBuffer> icb, id<MTLBuffer> ops,
                       uint32_t rows) {
    const MTLSize one = MTLSizeMake(1, 1, 1);
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g.encodePso];
    [e setBuffer:plan offset:0 atIndex:0];
    [e setBuffer:g.mdBuf offset:0 atIndex:1];
    [e setBuffer:g.layersBuf offset:0 atIndex:2];
    [e setBuffer:ops offset:0 atIndex:3];
    [e setBuffer:g.weights offset:0 atIndex:4];
    [e setBuffer:g.mem offset:0 atIndex:5];
    [e setBuffer:g.runBuf offset:0 atIndex:6];
    [e setBuffer:g.countBuf offset:0 atIndex:7];
    [e setBytes:&rows length:sizeof rows atIndex:8];
    [e useResource:icb usage:MTLResourceUsageWrite];
    [e dispatchThreadgroups:one threadsPerThreadgroup:one];
    [e endEncoding];
}

static bool gpu_finish(id<MTLCommandBuffer> cb, const char * what) {
    [cb commit];
    [cb waitUntilCompleted];
    const bool done = cb.status == MTLCommandBufferStatusCompleted;
    if (!done) {
        say("bonsai: %s: %s", what,
            cb.error.localizedDescription.UTF8String);
    }
    return done;
}

static id<MTLBuffer> weights_buffer(const struct llm * m,
                                    id<MTLDevice> dev) {
    const size_t pg = (size_t)getpagesize();
    return [dev newBufferWithBytesNoCopy:(void *)m->file
                length:(m->size + pg - 1) & ~(pg - 1)
                options:MTLResourceStorageModeShared deallocator:nil];
}

static void mem_init(const struct llm * m, uint8_t * mem, uint64_t bytes) {
    const struct ModelDesc * md = &m->md;
    memset(mem, 0, bytes);
    memcpy(mem + md->signs_dim,  signs_for(m, md->dim),   md->dim   * 4);
    memcpy(mem + md->signs_ffn,  signs_for(m, md->ffn),   md->ffn   * 4);
    memcpy(mem + md->signs_val,  signs_for(m, md->value), md->value * 4);
    memcpy(mem + md->signs_wide, signs_for(m, md->wide),  md->wide  * 4);
}

static Gpu * gpu_make(const struct llm * m, id<MTLDevice> dev,
                      id<MTLLibrary> lib, uint64_t mem_bytes) {
    id<MTLComputePipelineState> pso[K_COUNT];
    Gpu * g = [Gpu new];
    if (make_kernels(dev, lib, pso)) {
        g.kernels = [NSArray arrayWithObjects:pso count:K_COUNT];
        g.encodePso = make_pso(dev, lib, "encode_pass", false);
        g.weights = weights_buffer(m, dev);
        g.mem = shared_buffer(dev, mem_bytes);
    }
    const bool ready = g.encodePso && g.weights && g.mem;
    if (ready) {
        mem_init(m, g.mem.contents, mem_bytes);
        g.dev = dev;
        g.queue = [dev newCommandQueue];
        g.mdBuf = [dev newBufferWithBytes:&m->md length:sizeof m->md
                       options:MTLResourceStorageModeShared];
        g.layersBuf = [dev newBufferWithBytes:m->ldesc
                           length:m->md.layers * sizeof *m->ldesc
                           options:MTLResourceStorageModeShared];
        g.decOps = shared_buffer(dev, MAX_OPS * sizeof(struct Op));
        g.preOps = shared_buffer(dev, MAX_OPS * sizeof(struct Op));
        g.runBuf = shared_buffer(dev, sizeof(struct RunState));
        g.countBuf = shared_buffer(dev, sizeof(uint32_t));
        g.decIcb = make_icb(dev);
        g.preIcb = make_icb(dev);
        g.decPlan = make_plan(dev, lib, g.decIcb, pso);
        g.prePlan = make_plan(dev, lib, g.preIcb, pso);
    }
    return ready ? g : nil;
}

static uint32_t gpu_plan_decode(Gpu * g) {
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    gpu_encode(g, cb, g.decPlan, g.decIcb, g.decOps, 1);
    return gpu_finish(cb, "encode failed") ?
           *(const uint32_t *)g.countBuf.contents : 0;
}

static bool gpu_open(struct llm * m, uint64_t mem_bytes) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLLibrary> lib = dev ? load_lib(dev, &m->tensor) : nil;
        if (!lib) { say("bonsai: metal init failed"); }
        Gpu * g = lib ? gpu_make(m, dev, lib, mem_bytes) : nil;
        if (g) {
            m->dec_ops = gpu_plan_decode(g);
            m->gpu = (__bridge_retained void *)g;
        }
    }
    return m->dec_ops > 2 && m->dec_ops <= MAX_OPS;
}

static bool read_tokens(struct llm * m, const uint8_t * a, uint64_t count) {
    m->md.vocab = (uint32_t)count;
    m->tok_text = calloc(count + 1, sizeof *m->tok_text);
    m->tok_size = calloc(count + 1, sizeof *m->tok_size);
    const bool ready = tbl_open(&m->vocab_tbl, count) && m->tok_text &&
                       m->tok_size;
    for (uint64_t i = 0; ready && i < count; i++) {
        m->tok_size[i] = (int32_t)le64(a);
        m->tok_text[i] = a + 8;
        tbl_put(&m->vocab_tbl, a + 8, m->tok_size[i], (int32_t)i);
        a += 8 + le64(a);
    }
    return ready;
}

static bool read_merges(struct llm * m, const uint8_t * a, uint64_t count) {
    const bool ready = tbl_open(&m->merge_tbl, count);
    for (uint64_t i = 0; ready && i < count; i++) {
        tbl_put(&m->merge_tbl, a + 8, (int32_t)le64(a), (int32_t)i);
        a += 8 + le64(a);
    }
    return ready;
}

static bool read_types(struct llm * m, const uint8_t * a, uint64_t count) {
    m->tok_type = calloc(count + 1, sizeof *m->tok_type);
    for (uint64_t i = 0; m->tok_type && i < count; i++) {
        m->tok_type[i] = (int32_t)le32(a + i * 4);
    }
    return m->tok_type != NULL;
}

static bool read_widths(struct llm * m, const uint8_t * a, uint64_t count) {
    m->n_widths = count <= WIDTHS ? (int32_t)count : 0;
    for (int32_t i = 0; i < m->n_widths; i++) {
        m->widths[i] = (int32_t)le32(a + i * 4);
    }
    return true;
}

static bool read_signs(struct llm * m, const uint8_t * a, uint64_t count) {
    m->signs = malloc(count * 4);
    m->n_signs = m->signs ? (int32_t)count : 0;
    for (int32_t i = 0; i < m->n_signs; i++) {
        m->signs[i] = (int32_t)le32(a + i * 4) < 0 ? -1.0f : 1.0f;
    }
    return true;
}

static bool read_array(struct llm * m, const uint8_t * k, uint64_t ks,
                       const uint8_t * v) {
    static const struct {
        const char * key;
        uint32_t type;
        bool (* read)(struct llm * m, const uint8_t * a, uint64_t count);
    } map[] = {
        { "tokenizer.ggml.tokens",      STRING, read_tokens },
        { "tokenizer.ggml.merges",      STRING, read_merges },
        { "tokenizer.ggml.token_type",  I32,    read_types  },
        { "prism.hadamard.sign_widths", I32,    read_widths },
        { "prism.hadamard.sign_values", I32,    read_signs  }
    };
    const size_t n = sizeof map / sizeof map[0];
    size_t i = 0;
    while (i < n && (le32(v) != map[i].type || !key_is(k, ks, map[i].key))) {
        i++;
    }
    return i == n || map[i].read(m, v + 12, le64(v + 4));
}

static void read_scalar(struct llm * m, const uint8_t * k, uint64_t ks,
                        double v) {
    struct ModelDesc * md = &m->md;
    const struct { const char * key; uint32_t * u; int32_t * i; float * f; }
    map[] = {
        { "qwen35.block_count",               .u = &md->layers    },
        { "qwen35.embedding_length",          .u = &md->dim       },
        { "qwen35.feed_forward_length",       .u = &md->ffn       },
        { "qwen35.attention.head_count",      .u = &md->heads     },
        { "qwen35.attention.head_count_kv",   .u = &md->groups    },
        { "qwen35.attention.key_length",      .u = &md->head      },
        { "qwen35.rope.dimension_count",      .u = &md->rot       },
        { "qwen35.ssm.state_size",            .u = &md->dstate    },
        { "qwen35.ssm.group_count",           .u = &md->scans     },
        { "qwen35.ssm.time_step_rank",        .u = &md->vheads    },
        { "qwen35.ssm.conv_kernel",           .u = &md->kernel_sz },
        { "prism.hadamard.gdn_v_grouped",     .u = &md->grouped   },
        { "qwen35.full_attention_interval",   .i = &m->interval   },
        { "qwen35.context_length",            .i = &m->context    },
        { "qwen35.nextn_predict_layers",      .i = &m->drafts     },
        { "prism.hadamard.block_size",        .i = &m->had        },
        { "general.alignment",                .i = &m->alignment  },
        { "qwen35.rope.freq_base",            .f = &md->rope_base },
        { "qwen35.attention.layer_norm_rms_epsilon", .f = &md->eps }
    };
    for (size_t i = 0; i < sizeof map / sizeof map[0]; i++) {
        if (key_is(k, ks, map[i].key)) {
            if (map[i].u) { *map[i].u = (uint32_t)v; }
            if (map[i].i) { *map[i].i = (int32_t)v; }
            if (map[i].f) { *map[i].f = (float)v; }
        }
    }
}

static const uint8_t * read_pair(struct llm * m, const uint8_t * p,
                                 const uint8_t * end) {
    const uint8_t * type = skip_string(p, end);
    const uint8_t * v = type ? skip_bytes(type, end, 4) : NULL;
    const uint8_t * next = v ? skip_val(v, end, le32(type)) : NULL;
    if (next) {
        const uint32_t ty = le32(type);
        const uint64_t ks = le64(p);
        if (ty == ARRAY) {
            next = read_array(m, p + 8, ks, v) ? next : NULL;
        } else if (ty != STRING) {
            read_scalar(m, p + 8, ks, read_num(v, ty));
        }
    }
    return next;
}

static const uint8_t * skip_info(const uint8_t * p, const uint8_t * end) {
    const uint8_t * shape = skip_string(p, end);
    const bool sized = shape && skip_bytes(shape, end, 4) && le32(shape) <= 4;
    return sized ? skip_bytes(shape, end, le32(shape) * 8 + 16) : NULL;
}

static bool gguf_parse(struct llm * m) {
    const uint8_t * end = m->file + m->size;
    const uint8_t * p = m->size > HEADER && memcmp(m->file, "GGUF", 4) == 0 ?
                        m->file + HEADER : NULL;
    const uint64_t pairs = p ? le64(m->file + 16) : 0;
    m->n_tensors = p ? le64(m->file + 8) : 0;
    m->alignment = 32;
    for (uint64_t i = 0; p && i < pairs; i++) { p = read_pair(m, p, end); }
    m->infos = p;
    for (uint64_t i = 0; p && i < m->n_tensors; i++) { p = skip_info(p, end); }
    if (p) {
        const uint64_t al = m->alignment > 0 ? (uint64_t)m->alignment : 32;
        const uint64_t off = ((uint64_t)(p - m->file) + al - 1) / al * al;
        m->data = skip_bytes(m->file, end, off);
    }
    return m->data != NULL;
}

static void model_dims(struct llm * m, int32_t ctx) {
    struct ModelDesc * md = &m->md;
    const int32_t want = ctx > 0 ? ctx : CONTEXT;
    md->key = md->dstate * md->scans;
    md->value = md->dstate * md->vheads;
    md->conv = 2 * md->key + md->value;
    md->wide = md->heads * md->head;
    md->kv = md->groups * md->head;
    md->had = (uint32_t)m->had;
    m->capacity = want < m->context ? want : m->context;
    md->layers = m->drafts <= 0 ? md->layers :
                 m->drafts < (int32_t)md->layers ? md->layers - m->drafts : 0;
}

static bool model_supported(const struct llm * m) {
    const struct ModelDesc * md = &m->md;
    return md->layers && md->head == 256 && md->dstate == 128 &&
           md->kernel_sz == 4 && m->had >= 512 && m->had <= 4096 &&
           (m->had & (m->had - 1)) == 0 && m->interval &&
           m->capacity && md->vocab && m->tok_type && m->merge_tbl.key &&
           signs_for(m, md->dim) && signs_for(m, md->ffn) &&
           signs_for(m, md->value) && signs_for(m, md->wide);
}

static uint64_t widest_of(const struct ModelDesc * md) {
    const uint32_t a = md->dim > md->ffn ? md->dim : md->ffn;
    const uint32_t b = md->value > md->wide ? md->value : md->wide;
    return a > b ? a : b;
}

static void carve_scratch(struct ModelDesc * md, uint64_t * at) {
    md->signs_dim  = carve(at, md->dim * 4);
    md->signs_ffn  = carve(at, md->ffn * 4);
    md->signs_val  = carve(at, md->value * 4);
    md->signs_wide = carve(at, md->wide * 4);
    md->ids        = carve(at, CHUNK * 4);
    md->logits     = carve(at, (uint64_t)md->vocab * 4);
    md->x          = carve_rows(at, md->dim);
    md->normed     = carve_rows(at, md->dim);
    md->contrib    = carve_rows(at, md->dim);
    md->rotated    = carve_rows(at, md->dim);
    md->mixed      = carve_rows(at, md->conv);
    md->conv_out   = carve_rows(at, md->conv);
    md->z          = carve_rows(at, md->value);
    md->o          = carve_rows(at, md->value);
    md->beta       = carve_rows(at, md->vheads);
    md->alpha      = carve_rows(at, md->vheads);
    md->gate       = carve_rows(at, md->ffn);
    md->up         = carve_rows(at, md->ffn);
    md->qfull      = carve_rows(at, 2 * md->wide);
    md->q          = carve_rows(at, md->wide);
    md->qgate      = carve_rows(at, md->wide);
    md->mix        = carve_rows(at, md->wide);
    md->ks         = carve_rows(at, md->kv);
    md->vs         = carve_rows(at, md->kv);
    md->xq         = carve(at, (uint64_t)CHUNK * widest_of(md));
    md->xs         = carve(at, (uint64_t)CHUNK * widest_of(md) / 128 * 4);
}

static void layer_shared(struct llm * m, uint32_t l) {
    const struct ModelDesc * md = &m->md;
    struct LayerDesc * y = &m->ldesc[l];
    y->attn_norm = f32_off(m, "blk.%u.attn_norm.weight", l, md->dim, 0);
    y->post_norm = f32_off(m, "blk.%u.post_attention_norm.weight", l,
                           md->dim, 0);
    y->up   = ptq_off(m, "blk.%u.ffn_up.weight",   l, md->dim, md->ffn);
    y->gate = ptq_off(m, "blk.%u.ffn_gate.weight", l, md->dim, md->ffn);
    y->down = ptq_off(m, "blk.%u.ffn_down.weight", l, md->ffn, md->dim);
}

static void layer_recurrent(struct llm * m, uint32_t l, uint64_t * at) {
    const struct ModelDesc * md = &m->md;
    const uint32_t dim = md->dim, vheads = md->vheads;
    struct LayerDesc * y = &m->ldesc[l];
    y->recurrent = 1;
    y->qkv    = ptq_off(m, "blk.%u.attn_qkv.weight",  l, dim, md->conv);
    y->z      = ptq_off(m, "blk.%u.attn_gate.weight", l, dim, md->value);
    y->out    = ptq_off(m, "blk.%u.ssm_out.weight",   l, md->value, dim);
    y->beta   = f32_off(m, "blk.%u.ssm_beta.weight",  l, dim, vheads);
    y->alpha  = f32_off(m, "blk.%u.ssm_alpha.weight", l, dim, vheads);
    y->conv_w = f32_off(m, "blk.%u.ssm_conv1d.weight", l, md->kernel_sz,
                        md->conv);
    y->dt     = f32_off(m, "blk.%u.ssm_dt.bias",      l, vheads, 0);
    y->a      = f32_off(m, "blk.%u.ssm_a",            l, vheads, 0);
    y->scan_norm = f32_off(m, "blk.%u.ssm_norm.weight", l, md->dstate, 0);
    y->conv_s  = carve(at, (uint64_t)md->conv * (md->kernel_sz - 1) * 4);
    y->state_s = carve(at, (uint64_t)vheads * md->dstate * md->dstate * 4);
}

static void layer_attention(struct llm * m, uint32_t l, uint64_t * at) {
    const struct ModelDesc * md = &m->md;
    const uint32_t dim = md->dim;
    const uint64_t cache = (uint64_t)(m->capacity + 32) * md->kv * 2;
    struct LayerDesc * y = &m->ldesc[l];
    y->q = ptq_off(m, "blk.%u.attn_q.weight", l, dim, 2 * md->wide);
    y->k = ptq_off(m, "blk.%u.attn_k.weight", l, dim, md->kv);
    y->v = ptq_off(m, "blk.%u.attn_v.weight", l, dim, md->kv);
    y->out = ptq_off(m, "blk.%u.attn_output.weight", l, md->wide, dim);
    y->q_norm = f32_off(m, "blk.%u.attn_q_norm.weight", l, md->head, 0);
    y->k_norm = f32_off(m, "blk.%u.attn_k_norm.weight", l, md->head, 0);
    y->keys_s = carve(at, cache);
    y->vals_s = carve(at, cache);
}

static uint64_t model_layout(struct llm * m) {
    struct ModelDesc * md = &m->md;
    uint64_t at = 0;
    md->embed = ptq_off(m, "token_embd.weight", 0, md->dim, md->vocab);
    md->unembed = tensor_find(m, "output.weight", PTQ1_0, md->dim,
                              md->vocab) != UINT64_MAX ?
                  ptq_off(m, "output.weight", 0, md->dim, md->vocab) :
                  md->embed;
    md->output_norm = f32_off(m, "output_norm.weight", 0, md->dim, 0);
    carve_scratch(md, &at);
    m->gdn_begin = at;
    for (uint32_t l = 0; l < md->layers && !m->faults; l++) {
        const bool attends = (int32_t)(l + 1) % m->interval == 0;
        layer_shared(m, l);
        if (!attends) { layer_recurrent(m, l, &at); }
    }
    m->gdn_end = at;
    for (uint32_t l = 0; l < md->layers && !m->faults; l++) {
        if (!m->ldesc[l].recurrent) { layer_attention(m, l, &at); }
    }
    return at;
}

static bool model_open(struct llm * m) {
    m->ldesc = calloc(m->md.layers, sizeof *m->ldesc);
    m->picks = malloc((size_t)m->md.vocab * sizeof *m->picks);
    m->ids = malloc((size_t)m->capacity * 4);
    m->logits = calloc(m->md.vocab, 4);
    const bool ready = m->ldesc && m->picks && m->ids && m->logits;
    const uint64_t bytes = ready ? model_layout(m) : 0;
    return ready && !m->faults && gpu_open(m, bytes);
}

static const uint8_t * map_file(const char * path, size_t * size) {
    struct stat st = { 0 };
    const int fd = open(path, O_RDONLY);
    void * map = MAP_FAILED;
    if (fd >= 0) {
        if (fstat(fd, &st) == 0 && st.st_size > HEADER) {
            map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd,
                       0);
        }
        close(fd);
    }
    *size = (size_t)st.st_size;
    return map == MAP_FAILED ? NULL : map;
}

static struct llm * open_with(const char * path, int32_t context,
                              bool tensor) {
    struct llm * m = calloc(1, sizeof *m);
    if (m) {
        m->tensor = tensor;
        m->rng = 0x9E3779B97F4A7C15ull;
        m->file = map_file(path, &m->size);
        const bool parsed = m->file && gguf_parse(m);
        if (parsed) { model_dims(m, context); }
        if (!parsed || !model_supported(m) || !model_open(m)) {
            llm_close(m);
            m = NULL;
        }
    }
    return m;
}

struct llm * llm_open(const char * path, int32_t context) {
    return open_with(path, context, true);
}

void llm_close(struct llm * m) {
    if (m) {
        if (m->gpu) { CFRelease(m->gpu); }
        tbl_close(&m->vocab_tbl);
        tbl_close(&m->merge_tbl);
        free(m->tok_text);
        free(m->tok_size);
        free(m->tok_type);
        free(m->signs);
        free(m->ldesc);
        free(m->picks);
        free(m->ids);
        free(m->logits);
        free(m->fed.data);
        if (m->file) { munmap((void *)m->file, m->size); }
        free(m);
    }
}

int32_t llm_vocab(const struct llm * m)    { return (int32_t)m->md.vocab; }
int32_t llm_position(const struct llm * m) { return m->position; }
int32_t llm_capacity(const struct llm * m) { return m->capacity; }

void llm_reset(struct llm * m) {
    Gpu * g = (__bridge Gpu *)m->gpu;
    memset((uint8_t *)g.mem.contents + m->gdn_begin, 0,
           (size_t)(m->gdn_end - m->gdn_begin));
    m->position = 0;
    m->gap = 0;
    m->marked = 0;
    m->fed.len = 0;
}

static void gpu_execute(Gpu * g, id<MTLCommandBuffer> cb,
                        id<MTLIndirectCommandBuffer> icb, id<MTLBuffer> ops,
                        uint32_t count) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e useResource:g.weights usage:MTLResourceUsageRead];
    [e useResource:g.mem usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    [e useResource:ops usage:MTLResourceUsageRead];
    [e useResource:g.runBuf usage:MTLResourceUsageRead];
    [e executeCommandsInBuffer:icb withRange:NSMakeRange(0, count)];
    [e endEncoding];
}

static bool gpu_forward(struct llm * m, const int32_t * ids, uint32_t rows,
                        float * logits) {
    bool done = false;
    @autoreleasepool {
        Gpu * g = (__bridge Gpu *)m->gpu;
        uint8_t * base = g.mem.contents;
        struct RunState * rs = g.runBuf.contents;
        const bool dec = rows == 1;
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        memcpy(base + m->md.ids, ids, (size_t)rows * 4);
        rs->pos = (uint32_t)m->position;
        rs->gap = (uint32_t)m->gap;
        rs->rows = rows;
        if (!dec && rows != m->last_pre_rows) {
            gpu_encode(g, cb, g.prePlan, g.preIcb, g.preOps, rows);
            m->last_pre_rows = rows;
        }
        gpu_execute(g, cb, dec ? g.decIcb : g.preIcb,
                    dec ? g.decOps : g.preOps,
                    logits ? m->dec_ops : m->dec_ops - 2);
        done = gpu_finish(cb, "gpu");
        if (done) { m->position += (int32_t)rows; }
        if (done && logits) {
            memcpy(logits, base + m->md.logits, (size_t)m->md.vocab * 4);
        }
    }
    return done;
}

static bool feed_chunk(struct llm * m, const int32_t * ids, int32_t left,
                       float * logits) {
    const int32_t rows = left < CHUNK ? left : CHUNK;
    return gpu_forward(m, ids, (uint32_t)rows, rows == left ? logits : NULL);
}

static bool room_for(const struct llm * m, int32_t count) {
    return count <= m->capacity - m->position &&
           (int64_t)m->position + m->gap + count <= m->context;
}

bool llm_feed(struct llm * m, const int32_t * ids, int32_t count,
              float * logits) {
    const bool fits = count > 0 && room_for(m, count);
    int32_t known = 0, at = 0;
    while (fits && known < count && ids[known] >= 0 &&
           (uint32_t)ids[known] < m->md.vocab) {
        known++;
    }
    const bool valid = fits && known == count;
    while (valid && at < count &&
           feed_chunk(m, ids + at, count - at, logits)) {
        at += CHUNK;
    }
    return valid && at >= count;
}

static bool is_let(uint8_t c) {
    return ((c | 32) >= 'a' && (c | 32) <= 'z') || c >= 0x80;
}

static bool is_dig(uint8_t c) { return c >= '0' && c <= '9'; }
static bool is_spc(uint8_t c) { return c == ' ' || (c >= '\t' && c <= '\r'); }
static bool is_nl (uint8_t c) { return c == '\n' || c == '\r'; }

static bool is_mrk(uint8_t c) {
    return c && !is_let(c) && !is_dig(c) && !is_spc(c);
}

static int32_t run_is(const char * s, int32_t at, bool (* f)(uint8_t)) {
    while (s[at] && f((uint8_t)s[at])) { at++; }
    return at;
}

static int32_t contraction(const char * s) {
    const char a = s[0] == '\'' ? (char)(s[1] | 32) : 0;
    const char b = a && s[1] ? (char)(s[2] | 32) : 0;
    const bool two = (a == 'r' && b == 'e') || (a == 'v' && b == 'e') ||
                     (a == 'l' && b == 'l');
    const bool one = a == 's' || a == 't' || a == 'm' || a == 'd';
    return two ? 3 : one ? 2 : 0;
}

static int32_t space_end(const char * s, int32_t at) {
    const int32_t all = run_is(s, at, is_spc);
    int32_t end = s[all] && all - at > 1 ? all - 1 : all;
    for (int32_t i = at; i < all; i++) {
        if (is_nl((uint8_t)s[i])) { end = i + 1; }
    }
    return end > at ? end : at + 1;
}

static int32_t word_end(const char * s, int32_t at) {
    const uint8_t c = (uint8_t)s[at], nx = (uint8_t)s[at + 1];
    const int32_t suffix = contraction(s + at);
    int32_t end = at + 1;
    if (suffix > 0) {
        end = at + suffix;
    } else if (is_let(c)) {
        end = run_is(s, at, is_let);
    } else if (!is_dig(c) && !is_nl(c) && is_let(nx)) {
        end = run_is(s, at + 1, is_let);
    } else if (is_mrk(c) || (c == ' ' && is_mrk(nx))) {
        end = run_is(s, run_is(s, at + (c == ' '), is_mrk), is_nl);
    } else if (!is_dig(c)) {
        end = space_end(s, at);
    }
    return end;
}

static int32_t bpe_byte(uint8_t * out, uint8_t c) {
    const bool plain = (c >= 33 && c <= 126) || (c >= 161 && c != 173);
    const uint32_t code = plain ? c :
                          256u + (c <= 32 ? c : c <= 160 ? c - 94 : 67);
    const bool wide = code >= 128;
    out[0] = (uint8_t)(wide ? 0xC0 | (code >> 6) : code);
    if (wide) { out[1] = (uint8_t)(0x80 | (code & 63)); }
    return wide ? 2 : 1;
}

static uint32_t bpe_char(uint32_t code) {
    const uint32_t c = code - 256;
    return code < 256 ? code : c <= 32 ? c : c == 67 ? 173 : c + 94;
}

static void pieces_split(struct pieces * w, const char * s, int32_t n) {
    w->count = n;
    w->used = 0;
    for (int32_t i = 0; i < n; i++) {
        w->at[i] = w->used;
        w->size[i] = bpe_byte(w->text + w->used, (uint8_t)s[i]);
        w->used += w->size[i];
    }
}

static int32_t pair_rank(const struct llm * m, const struct pieces * w,
                         int32_t i) {
    int32_t rank = -1;
    if (i + 1 < w->count) {
        const int32_t a = w->size[i], b = w->size[i + 1];
        uint8_t k[WORD * 2 + 1];
        memcpy(k, w->text + w->at[i], (size_t)a);
        k[a] = ' ';
        memcpy(k + a + 1, w->text + w->at[i + 1], (size_t)b);
        rank = tbl_find(&m->merge_tbl, k, a + 1 + b);
    }
    return rank;
}

static int32_t best_rank(const struct llm * m, const struct pieces * w) {
    int32_t best = -1;
    for (int32_t i = 0; i + 1 < w->count; i++) {
        const int32_t rank = pair_rank(m, w, i);
        if (rank >= 0 && (best < 0 || rank < best)) { best = rank; }
    }
    return best;
}

static void pieces_join(const struct llm * m, struct pieces * w,
                        int32_t rank) {
    int32_t i = 0, kept = 0;
    while (i < w->count) {
        const bool join = pair_rank(m, w, i) == rank;
        w->at[kept] = w->at[i];
        w->size[kept] = w->size[i] + (join ? w->size[i + 1] : 0);
        kept++;
        i += join ? 2 : 1;
    }
    w->count = kept;
}

static void seq_push(struct sequence * q, int32_t id) {
    if (q->count < q->cap) { q->ids[q->count] = id; }
    q->count++;
}

static void encode_word(const struct llm * m, const char * s, int32_t n,
                        struct sequence * out) {
    struct pieces w;
    pieces_split(&w, s, n);
    const int32_t whole = tbl_find(&m->vocab_tbl, w.text, w.used);
    if (whole >= 0) {
        seq_push(out, whole);
    } else {
        int32_t rank = best_rank(m, &w);
        while (rank >= 0) {
            pieces_join(m, &w, rank);
            rank = best_rank(m, &w);
        }
        for (int32_t i = 0; i < w.count; i++) {
            const int32_t id = tbl_find(&m->vocab_tbl, w.text + w.at[i],
                                        w.size[i]);
            seq_push(out, id >= 0 ? id : 0);
        }
    }
}

static int32_t special_at(const struct llm * m, const char * p,
                          int32_t * sz) {
    const char * cl = p[0] == '<' ? memchr(p, '>', strnlen(p, 40)) : NULL;
    const int32_t n = cl ? (int32_t)(cl - p) + 1 : 0;
    const int32_t id = n ? tbl_find(&m->vocab_tbl, (const uint8_t *)p, n)
                         : -1;
    *sz = n;
    return id >= 0 && (m->tok_type[id] == 3 || m->tok_type[id] == 4) ? id
                                                                     : -1;
}

int32_t llm_encode(const struct llm * m, const char * s, int32_t * ids,
                   int32_t cap) {
    struct sequence out = { ids, 0, cap };
    int32_t at = 0;
    while (s[at]) {
        int32_t stop = at, sz = 0;
        while (s[stop] && special_at(m, s + stop, &sz) < 0) { stop++; }
        while (at < stop) {
            const int32_t end = word_end(s, at);
            const int32_t span = (end < stop ? end : stop) - at;
            const int32_t cut = span < WORD ? span : WORD;
            encode_word(m, s + at, cut, &out);
            at += cut;
        }
        if (s[at]) {
            seq_push(&out, special_at(m, s + at, &sz));
            at += sz;
        }
    }
    return out.count;
}

int32_t llm_text(const struct llm * m, int32_t id, char * text, int32_t cap) {
    const uint8_t * p = m->tok_text[id];
    const bool raw = m->tok_type[id] == 4;
    const int32_t size = raw || m->tok_type[id] == 1 ? m->tok_size[id] : 0;
    int32_t at = 0, i = 0;
    while (i < size && at + 1 < cap) {
        const bool wide = !raw && p[i] >= 0xC0 && i + 1 < size;
        const uint32_t code = wide ?
            ((uint32_t)(p[i] & 31) << 6 | (p[i + 1] & 63)) : p[i];
        text[at++] = (char)bpe_char(code);
        i += wide ? 2 : 1;
    }
    text[at] = 0;
    return at;
}

bool llm_end(const struct llm * m, int32_t id) {
    return id < 0 || (uint32_t)id >= m->md.vocab || m->tok_type[id] == 3;
}

static int pick_cmp(const void * a, const void * b) {
    const float x = ((const struct pick *)a)->p;
    const float y = ((const struct pick *)b)->p;
    return (x < y) - (x > y);
}

static int32_t pick_best(const struct llm * m, const float * logits) {
    int32_t best = 0;
    for (int32_t i = 1; i < (int32_t)m->md.vocab; i++) {
        if (logits[i] > logits[best]) { best = i; }
    }
    return best;
}

static float random_unit(struct llm * m) {
    m->rng ^= m->rng >> 12;
    m->rng ^= m->rng << 25;
    m->rng ^= m->rng >> 27;
    return (float)((m->rng * 2685821657736338717ull) >> 40) / 16777216.0f;
}

static int32_t pick_random(struct llm * m, const float * logits, float top,
                           float temp, float top_p, int32_t top_k) {
    int32_t n = 0, kept = 0, idx = 0;
    float total = 0, sum = 0;
    for (int32_t i = 0; i < (int32_t)m->md.vocab; i++) {
        const float p = expf((logits[i] - top) / temp);
        if (p > 1e-6f) { m->picks[n++] = (struct pick){ p, i }; }
    }
    qsort(m->picks, (size_t)n, sizeof *m->picks, pick_cmp);
    n = top_k > 0 && top_k < n ? top_k : n;
    for (int32_t i = 0; i < n; i++) { total += m->picks[i].p; }
    const float cut = (top_p > 0 && top_p < 1 ? top_p : 1) * total;
    while (kept < n && sum < cut) { sum += m->picks[kept++].p; }
    const float target = random_unit(m) * sum;
    float run = m->picks[0].p;
    while (idx + 1 < kept && run < target) { run += m->picks[++idx].p; }
    return m->picks[idx].id;
}

int32_t llm_sample(struct llm * m, const float * logits, float temp,
                   float top_p, int32_t top_k) {
    const int32_t best = pick_best(m, logits);
    return temp <= 0.0f ? best :
           pick_random(m, logits, logits[best], temp, top_p, top_k);
}

static void b_push(struct bytes * b, const void * d, size_t n) {
    size_t g = b->cap ? b->cap : 4096;
    while (g < b->len + n + 1) { g *= 2; }
    char * nx = g > b->cap ? realloc(b->data, g) : b->data;
    if (nx) {
        b->data = nx;
        b->cap = g;
        memcpy(b->data + b->len, d, n);
        b->len += n;
        b->data[b->len] = 0;
    }
}

static void b_add(struct bytes * b, const char * s) {
    b_push(b, s, strlen(s));
}

static size_t utf8_whole(const char * p, size_t n) {
    size_t b = 0;
    while (b < 3 && b < n && ((uint8_t)p[n - 1 - b] & 0xC0) == 0x80) { b++; }
    const uint8_t l = n > b ? (uint8_t)p[n - 1 - b] : 0;
    const size_t need = l >= 0xF0 ? 4 : l >= 0xE0 ? 3 : l >= 0xC0 ? 2 : 1;
    return need > b + 1 ? n - b - 1 : n;
}

static void chat_prompt(struct bytes * b, const char * const * roles,
                        const char * const * contents, int32_t count,
                        bool think) {
    static const char * const nothink = "<think>\n\n</think>\n\n";
    for (int32_t i = 0; i < count; i++) {
        b_add(b, "<|im_start|>");
        b_add(b, roles[i]);
        b_add(b, "\n");
        if (strcmp(roles[i], "assistant") == 0) {
            b_add(b, strstr(contents[i], "</think>") ? "<think>\n" : nothink);
        }
        b_add(b, contents[i]);
        b_add(b, "<|im_end|>\n");
    }
    b_add(b, "<|im_start|>assistant\n");
    b_add(b, think ? "<think>\n" : nothink);
}

static bool user_at(const struct bytes * b, size_t at) {
    static const char tag[] = "<|im_start|>user\n";
    return b->len - at >= sizeof tag - 1 &&
           memcmp(b->data + at, tag, sizeof tag - 1) == 0;
}

static size_t user_next(const struct bytes * b, size_t from) {
    size_t at = from;
    while (at < b->len && !user_at(b, at)) { at++; }
    return at;
}

static int32_t part_count(struct llm * m, const struct bytes * b, size_t from,
                          size_t to) {
    char * part = malloc(to - from + 1);
    int32_t n = INT32_MAX;
    if (part) {
        memcpy(part, b->data + from, to - from);
        part[to - from] = 0;
        n = llm_encode(m, part, m->ids, m->capacity);
    }
    free(part);
    return n;
}

static int32_t mark_pick(const int32_t * marks, int32_t count, int64_t used,
                         int64_t goal) {
    int32_t i = 0;
    while (i + 1 < count && used - ((int64_t)marks[i] - marks[0]) > goal) {
        i++;
    }
    return i;
}

static void marks_drop(struct llm * m, int32_t first, int32_t cut) {
    const int32_t count = m->marked - first;
    for (int32_t i = 0; i < count; i++) {
        const int32_t mark = m->marks[first + i];
        m->marks[i] = mark > cut ? mark - cut : 0;
    }
    m->marked = count;
}

static void rows_cut(struct llm * m, int32_t a, int32_t b) {
    uint8_t * mem = (uint8_t *)((__bridge Gpu *)m->gpu).mem.contents;
    const uint64_t row = (uint64_t)m->md.kv * 2;
    const size_t moved = (size_t)((uint64_t)(m->position - b) * row);
    for (uint32_t l = 0; l < m->md.layers; l++) {
        if (!m->ldesc[l].recurrent) {
            const struct LayerDesc * y = &m->ldesc[l];
            memmove(mem + y->keys_s + a * row, mem + y->keys_s + b * row,
                    moved);
            memmove(mem + y->vals_s + a * row, mem + y->vals_s + b * row,
                    moved);
        }
    }
    m->position -= b - a;
    m->gap += b - a;
}

static void room_make(struct llm * m, int32_t need) {
    const int64_t used = (int64_t)m->position + need;
    if (used > m->capacity && m->marked > 0 && m->marked <= MARKS &&
        m->gap >= 0 && used + m->gap <= m->context) {
        const int32_t pick = mark_pick(m->marks, m->marked, used,
                                       m->capacity / 2);
        const int32_t a = m->marks[0];
        const int32_t b = m->marks[pick];
        if (0 <= a && a < b && b <= m->position &&
            used - (b - a) <= m->capacity) {
            rows_cut(m, a, b);
            marks_drop(m, pick, b - a);
        }
    }
}

static void marks_note(struct llm * m, const struct bytes * b, size_t from) {
    size_t at = user_next(b, from);
    int64_t row = (int64_t)m->position - part_count(m, b, at, b->len);
    while (at < b->len) {
        const size_t next = user_next(b, at + 1);
        if (0 <= row && row <= INT32_MAX && m->marked < MARKS) {
            m->marks[m->marked] = (int32_t)row;
            m->marked++;
        }
        row += part_count(m, b, at, next);
        at = next;
    }
}

static bool room_feed(struct llm * m, const int32_t * ids, int32_t count,
                      int32_t spare, float * logits) {
    if (count > 0) { room_make(m, count + spare); }
    return room_for(m, count + spare) && llm_feed(m, ids, count, logits);
}

static bool text_feed(struct llm * m, const char * text, int32_t spare,
                      float * logits) {
    const int32_t n = llm_encode(m, text, m->ids, m->capacity);
    return n <= m->capacity && room_feed(m, m->ids, n, spare, logits);
}

static const char * const chat_end = "<|im_end|>\n";

static int32_t close_count(struct llm * m) {
    return llm_encode(m, chat_end, m->ids, m->capacity);
}

static bool prompt_extend(struct llm * m, const struct bytes * prompt) {
    const size_t from = m->fed.len;
    const int32_t spare = close_count(m);
    const int32_t marked = m->marked;
    if (user_at(prompt, from) && m->marked < MARKS) {
        m->marks[m->marked] = m->position;
        m->marked++;
    }
    const bool fed = text_feed(m, prompt->data + from, spare, m->logits);
    if (fed) {
        b_add(&m->fed, prompt->data + from);
        marks_note(m, prompt, from + 1);
    } else {
        m->marked = marked;
    }
    return fed;
}

static size_t keep_from(struct llm * m, const struct bytes * b,
                        size_t first) {
    int64_t count = part_count(m, b, 0, b->len);
    const int64_t goal = count > m->capacity ? m->capacity / 2 : m->capacity;
    size_t from = first;
    size_t next = user_next(b, first < b->len ? first + 1 : first);
    while (count > goal && next < b->len) {
        count -= part_count(m, b, from, next);
        from = next;
        next = user_next(b, next + 1);
    }
    return from;
}

static int32_t text_fit(struct llm * m, const struct bytes * b, size_t first,
                        size_t from) {
    const int32_t head = part_count(m, b, 0, first);
    const int32_t rest = head <= m->capacity ?
        llm_encode(m, b->data + from, m->ids + head, m->capacity - head) :
        INT32_MAX;
    const int64_t need = (int64_t)head + rest;
    return need > 0 && need <= m->capacity ? (int32_t)need : 0;
}

static bool prompt_reread(struct llm * m, const struct bytes * prompt) {
    const size_t first = user_next(prompt, 0);
    const size_t from = keep_from(m, prompt, first);
    const int32_t count = text_fit(m, prompt, first, from);
    if (count > 0) { llm_reset(m); }
    const bool fed = count > 0 && llm_feed(m, m->ids, count, m->logits);
    if (fed) {
        b_add(&m->fed, prompt->data);
        marks_note(m, prompt, from);
    }
    return fed;
}

static bool chat_feed(struct llm * m, const struct bytes * prompt) {
    const bool extends = m->fed.len == 0 ||
        (m->fed.len < prompt->len &&
         memcmp(m->fed.data, prompt->data, m->fed.len) == 0);
    return prompt->len < INT32_MAX &&
           ((extends && prompt_extend(m, prompt)) ||
            prompt_reread(m, prompt));
}

static const char * const out_of_time =
    "\n\nOkay, I am out of time to think. Let me give the final answer "
    "based on what I have worked out so far.\n</think>\n\n";

struct turn {
    struct bytes * text;
    size_t sent;
    int32_t * counts;
    int32_t thought;
    int32_t spare;
    bool thinking;
};

static void penalize(struct llm * m, const struct llm_reply * r,
                     const int32_t * counts) {
    const float repeat = r->repetition_penalty > 0 ? r->repetition_penalty
                                                   : 1.0f;
    const bool any = counts && (r->presence_penalty != 0 ||
                     r->frequency_penalty != 0 || repeat != 1.0f);
    for (int32_t i = 0; any && i < (int32_t)m->md.vocab; i++) {
        if (counts[i] > 0) {
            const float l = m->logits[i];
            m->logits[i] = (l > 0 ? l / repeat : l * repeat) -
                           r->presence_penalty -
                           r->frequency_penalty * (float)counts[i];
        }
    }
}

static bool turn_send(const struct llm_reply * r, struct turn * t) {
    const size_t whole = utf8_whole(t->text->data, t->text->len);
    const bool alive = whole == t->sent ||
                       r->sink(r->context, t->text->data + t->sent,
                               (int32_t)(whole - t->sent));
    t->sent = whole;
    return alive;
}

static bool think_close(struct llm * m, const struct llm_reply * r,
                        struct turn * t, const char * close) {
    const bool fed = text_feed(m, close, t->spare, m->logits);
    t->thinking = false;
    if (fed) { b_add(t->text, close); }
    return fed && turn_send(r, t);
}

static bool think_spent(const struct llm_reply * r, const struct turn * t) {
    const bool line = t->text->len > 0 &&
                      t->text->data[t->text->len - 1] == '\n';
    const bool soft = r->think_soft > 0 && t->thought >= r->think_soft &&
                      line;
    const bool hard = r->think_hard > 0 && t->thought >= r->think_hard;
    return t->thinking && (soft || hard);
}

static bool turn_take(struct llm * m, const struct llm_reply * r,
                      struct turn * t, int32_t tok) {
    char piece[256];
    const int32_t n = llm_text(m, tok, piece, sizeof piece);
    b_push(t->text, piece, (size_t)n);
    if (t->counts) { t->counts[tok]++; }
    t->thinking = t->thinking && strcmp(piece, "</think>") != 0;
    t->thought += t->thinking ? 1 : 0;
    return turn_send(r, t) &&
           (!think_spent(r, t) || think_close(m, r, t, out_of_time));
}

static int32_t turn_next(struct llm * m, const struct llm_reply * r,
                         struct turn * t) {
    penalize(m, r, t->counts);
    const int32_t tok = llm_sample(m, m->logits, r->temperature, r->top_p,
                                   r->top_k);
    const bool cut = t->thinking && llm_end(m, tok) &&
                     think_close(m, r, t, "</think>\n\n");
    return cut ? turn_next(m, r, t) : tok;
}

static int32_t chat_reply(struct llm * m, const struct llm_reply * r,
                          struct bytes * text) {
    struct turn t = { .text = text, .thinking = r->think,
                      .spare = close_count(m),
                      .counts = calloc(m->md.vocab, sizeof(int32_t)) };
    int32_t made = 0;
    bool alive = true;
    b_add(text, "");
    int32_t tok = turn_next(m, r, &t);
    while (alive && made < r->limit && !llm_end(m, tok) &&
           room_feed(m, &tok, 1, t.spare, m->logits)) {
        alive = turn_take(m, r, &t, tok);
        tok = turn_next(m, r, &t);
        made++;
    }
    if (alive && text->len > t.sent) {
        r->sink(r->context, text->data + t.sent,
                (int32_t)(text->len - t.sent));
    }
    free(t.counts);
    return made;
}

static void chat_end_turn(struct llm * m, const struct bytes * text) {
    if (text_feed(m, chat_end, 0, NULL)) {
        b_push(&m->fed, text->data, text->len);
        b_add(&m->fed, chat_end);
    } else {
        llm_reset(m);
    }
}

int32_t llm_chat(struct llm * m, const char * const * roles,
                 const char * const * contents, int32_t count,
                 const struct llm_reply * r) {
    struct bytes prompt = { 0 }, text = { 0 };
    int32_t made = -1;
    if (!m->replying) {
        chat_prompt(&prompt, roles, contents, count, r->think);
        m->replying = chat_feed(m, &prompt);
        if (m->replying) {
            made = chat_reply(m, r, &text);
            chat_end_turn(m, &text);
        }
        m->replying = false;
    }
    free(prompt.data);
    free(text.data);
    return made;
}

struct state_head {
    char magic[8];
    uint32_t key;
    int32_t position;
    uint64_t model;
    uint64_t fed;
    uint64_t gap;
};

static uint64_t kv_bytes(const struct llm * m, int32_t position) {
    return (uint64_t)position * m->md.kv * 2;
}

static uint64_t state_bytes(const struct llm * m, int32_t position,
                            uint64_t fed) {
    uint64_t total = sizeof(struct state_head) + fed +
                     (m->gdn_end - m->gdn_begin);
    for (uint32_t l = 0; l < m->md.layers; l++) {
        total += m->ldesc[l].recurrent ? 0 : 2 * kv_bytes(m, position);
    }
    return total;
}

static bool blob_io(FILE * f, uint8_t * p, uint64_t size, bool saving) {
    return (saving ? fwrite(p, 1, size, f) : fread(p, 1, size, f)) == size;
}

static bool state_io(struct llm * m, FILE * f, int32_t position,
                     bool saving) {
    uint8_t * mem = (uint8_t *)((__bridge Gpu *)m->gpu).mem.contents;
    const uint64_t rows = kv_bytes(m, position);
    const bool scans = blob_io(f, mem + m->gdn_begin,
                               m->gdn_end - m->gdn_begin, saving);
    uint32_t l = 0;
    while (scans && l < m->md.layers && (m->ldesc[l].recurrent ||
           (blob_io(f, mem + m->ldesc[l].keys_s, rows, saving) &&
            blob_io(f, mem + m->ldesc[l].vals_s, rows, saving)))) {
        l++;
    }
    return scans && l == m->md.layers;
}

static struct state_head state_head_of(const struct llm * m,
                                       const char * key) {
    const struct state_head h = {
        .magic = "bonsai2",
        .key = hash((const uint8_t *)key, (int32_t)strlen(key)),
        .position = m->position, .model = m->size, .fed = m->fed.len,
        .gap = (uint64_t)m->gap };
    return h;
}

bool llm_state_save(struct llm * m, const char * path, const char * key) {
    const struct state_head head = state_head_of(m, key);
    FILE * f = fopen(path, "wb");
    const bool written = f && fwrite(&head, sizeof head, 1, f) == 1 &&
        (head.fed == 0 || fwrite(m->fed.data, 1, head.fed, f) == head.fed) &&
        state_io(m, f, head.position, true);
    const bool closed = f && fclose(f) == 0;
    if (f && !(written && closed)) { remove(path); }
    return written && closed;
}

static bool state_fits(const struct llm * m, const struct state_head * h,
                       const char * key, FILE * f) {
    const struct state_head want = state_head_of(m, key);
    struct stat st = { 0 };
    return fstat(fileno(f), &st) == 0 &&
           memcmp(h->magic, want.magic, sizeof h->magic) == 0 &&
           h->key == want.key && h->model == want.model &&
           h->position >= 0 && h->position <= m->capacity &&
           h->position <= m->context &&
           h->gap <= (uint64_t)(m->context - h->position) &&
           h->fed < (uint64_t)st.st_size &&
           state_bytes(m, h->position, h->fed) == (uint64_t)st.st_size;
}

static bool state_read(struct llm * m, FILE * f,
                       const struct state_head * h) {
    char * text = malloc((size_t)h->fed + 1);
    llm_reset(m);
    const bool read = text && fread(text, 1, (size_t)h->fed, f) == h->fed &&
                      state_io(m, f, h->position, false);
    if (read) {
        b_push(&m->fed, text, (size_t)h->fed);
        m->position = h->position;
        m->gap = (int32_t)h->gap;
    } else {
        llm_reset(m);
    }
    free(text);
    return read;
}

bool llm_state_load(struct llm * m, const char * path, const char * key) {
    struct state_head head = { 0 };
    FILE * f = fopen(path, "rb");
    const bool loaded = f && fread(&head, sizeof head, 1, f) == 1 &&
                        state_fits(m, &head, key, f) &&
                        state_read(m, f, &head);
    if (f) { fclose(f); }
    return loaded;
}

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static void mem_mib(uint64_t * foot, uint64_t * rss) {
    task_vm_info_data_t info = { 0 };
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info,
                  &cnt) == KERN_SUCCESS) {
        *foot = info.phys_footprint >> 20;
        *rss  = info.resident_size >> 20;
    }
}

static void bench_ids(int32_t * ids, int32_t count, int32_t first,
                      int32_t step) {
    for (int32_t k = 0; k < count; k++) {
        ids[k] = first + (int32_t)((int64_t)k * step % 9000);
    }
}

static bool bench_round(struct llm * m, const int32_t * deep, int32_t depth,
                        const char * label) {
    int32_t prompt[READ];
    uint64_t foot = 0, rss = 0;
    bench_ids(prompt, READ, 1000, 37);
    llm_reset(m);
    const double t0 = now_s();
    const bool laid = depth == 0 || llm_feed(m, deep, depth, NULL);
    const double t1 = now_s();
    const bool fed = laid && llm_feed(m, prompt, READ, m->logits);
    const double t2 = now_s();
    int32_t tok = pick_best(m, m->logits), w = 0;
    while (fed && w < WRITE && llm_feed(m, &tok, 1, m->logits)) {
        tok = pick_best(m, m->logits);
        w++;
    }
    const double t3 = now_s();
    const bool complete = fed && w == WRITE;
    mem_mib(&foot, &rss);
    if (complete) {
        printf("%sd%d pp%d %.1f t/s  tg%d %.1f t/s  rss %llu MiB  "
               "foot %llu MiB  (%.2f s)\n",
               label, depth, READ, (double)READ / (t2 - t1),
               WRITE, (double)WRITE / (t3 - t2), rss, foot, t3 - t0);
    } else {
        printf("%sd%d failed after %d of %d tokens\n", label, depth, w,
               WRITE);
    }
    fflush(stdout);
    return complete;
}

int32_t llm_bench(struct llm * m, int32_t depth, int32_t rounds) {
    int32_t * deep = depth > 0 ? malloc((size_t)depth * 4) : NULL;
    Gpu * g = (__bridge Gpu *)m->gpu;
    uint64_t foot = 0, rss = 0;
    bench_ids(deep, deep ? depth : 0, 2000, 53);
    mem_mib(&foot, &rss);
    printf("bonsai.metal %s %s ctx %d ops %u  rss %llu MiB  "
           "footprint %llu MiB\n", g.dev.name.UTF8String,
           m->tensor ? "tensor" : "simdgroup", m->capacity, m->dec_ops, rss,
           foot);
    int32_t r = 0;
    while (r <= rounds && bench_round(m, deep, deep ? depth : 0,
                                      r == 0 ? "warm " : "")) {
        r++;
    }
    free(deep);
    return r > rounds ? 0 : 1;
}

#ifndef NO_MAIN
static bool put_sink(void * ctx, const char * t, int32_t n) {
    (void)ctx;
    fwrite(t, 1, (size_t)n, stdout);
    fflush(stdout);
    return true;
}

static int opt_at(int argc, const char ** argv, const char * k) {
    int i = 2;
    while (i < argc && strcmp(argv[i], k) != 0) { i++; }
    return i;
}

static const char * opt(int argc, const char ** argv, const char * k,
                        const char * d) {
    const int i = opt_at(argc, argv, k);
    return i + 1 < argc ? argv[i + 1] : d;
}

static int opt_int(int argc, const char ** argv, const char * k,
                   const char * d) {
    return atoi(opt(argc, argv, k, d));
}

static int run_prompt(struct llm * m, int argc, const char ** argv) {
    const char * role = "user";
    const char * prompt = opt(argc, argv, "--prompt",
                              "What is the capital of France?");
    const int32_t think = opt_int(argc, argv, "--think", "0");
    const struct llm_reply r = {
        .temperature = (float)atof(opt(argc, argv, "--temp", "0")),
        .top_p = 0.8f,
        .repetition_penalty = 1.0f,
        .think = think > 0,
        .think_hard = think,
        .limit = opt_int(argc, argv, "--limit", "512"),
        .sink = put_sink
    };
    const int32_t made = llm_chat(m, &role, &prompt, 1, &r);
    putchar('\n');
    return made >= 0 ? 0 : 1;
}

int main(int argc, const char ** argv) {
    const int context = opt_int(argc, argv, "--context", "8192");
    const bool tensor = opt_at(argc, argv, "--no-tensor") >= argc;
    struct llm * m = argc > 1 ? open_with(argv[1], context, tensor) : NULL;
    int st = 1;
    if (!m) {
        say("usage: bonsai model.gguf [--prompt text | --bench] [--depth n] "
            "[--rounds n] [--temp f] [--limit n] [--context n] [--think n] "
            "[--no-tensor]");
    } else if (opt_at(argc, argv, "--bench") < argc) {
        st = llm_bench(m, opt_int(argc, argv, "--depth", "0"),
                       opt_int(argc, argv, "--rounds", "3"));
    } else {
        st = run_prompt(m, argc, argv);
    }
    llm_close(m);
    return st;
}
#endif
