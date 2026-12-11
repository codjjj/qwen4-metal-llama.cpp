#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <time.h>

typedef MTLCommandBufferStatus (*ggml_metal_cb_status_fn)(id, SEL);

static inline double ggml_metal_now_sec(void) {
    return (double) clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
}

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // coalesced output-extraction readbacks: pending get_tensor_async blits accumulate in this one command buffer until it is flushed (committed) by ggml_metal_flush_readbacks; see that function for the rationale
    id<MTLCommandBuffer>      cmd_buf_rd;
    id<MTLBlitCommandEncoder> enc_rd;
    int                       n_rd;
    size_t                    n_rd_bytes;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;

    // adaptive command buffer chunking config (env: GGML_METAL_N_NODES_CHUNK, GGML_METAL_ADAPTIVE_CBS, GGML_METAL_ADAPTIVE_HEAD)
    int  n_nodes_chunk;
    int  adaptive_cbs;
    int  adaptive_head;
    bool use_safe_chunk;      // watchdog fallback to 256-node chunks when recent compute waits > 250 ms
    bool has_compute_pending; // true when a compute graph submit awaits synchronize()

    // low-latency spin-poll completion wait (opt-out: GGML_METAL_POWER_SAVE_WAIT=1, budget: GGML_METAL_SPIN_WAIT_MS)
    bool                    use_spin_wait;
    uint64_t                spin_wait_ns;
    double                  prev_wait_ms;
    Class                   cb_status_cls;
    ggml_metal_cb_status_fn cb_status_fn;

    // optional per-CB attribution trace (env: GGML_METAL_CB_TRACE=1|2)
    int                  cb_trace;
    int                  cb_trace_calls;
    int                  cb_trace_n_nodes;
    int                  cb_trace_n_cbs;
    double               cb_trace_enter_s;
    double               cb_trace_exit_s;
    double               cb_trace_prev_sync_s;
    id<MTLCommandBuffer> cb_trace_cbs[128];
    int                  cb_trace_i0[128];
    int                  cb_trace_i1[128];
    double               cb_trace_t_start[128];
    double               cb_trace_t_init[128];
    double               cb_trace_t_enc[128];
    double               cb_trace_t_commit[128];
    id<MTLCommandBuffer> cb_trace_rd_cb;
    double               cb_trace_rd_commit_s;
    int                  cb_trace_rd_n;
    size_t               cb_trace_rd_bytes;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        {
            const char * val = getenv("GGML_METAL_N_NODES_CHUNK");
            res->n_nodes_chunk = (val && val[0]) ? MAX(0, atoi(val)) : 0;
        }
        {
            const char * val = getenv("GGML_METAL_ADAPTIVE_CBS");
            int n = (val && val[0]) ? atoi(val) : 4;
            res->adaptive_cbs = MAX(1, MIN(n, 16));
        }
        {
            const char * val = getenv("GGML_METAL_ADAPTIVE_HEAD");
            int h = (val && val[0]) ? atoi(val) : 256;
            res->adaptive_head = MAX(32, MIN(h, 1024));
        }

        {
            const char * val = getenv("GGML_METAL_POWER_SAVE_WAIT");
            res->use_spin_wait = !(val && val[0] != '\0' && val[0] != '0');
        }
        {
            const char * val = getenv("GGML_METAL_SPIN_WAIT_MS");
            int ms = (val && val[0]) ? atoi(val) : 25;
            if (ms <= 0) {
                res->use_spin_wait = false;
                res->spin_wait_ns  = 0;
            } else {
                res->spin_wait_ns  = (uint64_t) ms * 1000000ULL;
            }
        }
        res->use_safe_chunk      = false;
        res->has_compute_pending = false;
        res->prev_wait_ms        = 0.0;
        res->cb_status_cls       = Nil;
        res->cb_status_fn        = NULL;

        {
            const char * val = getenv("GGML_METAL_CB_TRACE");
            res->cb_trace = (val && val[0]) ? atoi(val) : 0;
        }
        res->cb_trace_calls       = 0;
        res->cb_trace_n_nodes     = 0;
        res->cb_trace_n_cbs       = 0;
        res->cb_trace_prev_sync_s = 0.0;
        res->cb_trace_rd_cb       = nil;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;
        res->cmd_buf_rd   = nil;
        res->enc_rd       = nil;
        res->n_rd         = 0;
        res->n_rd_bytes   = 0;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

static void ggml_metal_flush_readbacks(ggml_metal_t ctx);

void ggml_metal_free(ggml_metal_t ctx) {
    ggml_metal_flush_readbacks(ctx);
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

// commit the pending coalesced readback buffer, if any.
//
// get_tensor_async no longer commits one command buffer per readback: the blits of one output extraction (h_nextn rows, sampled token, candidates) share a single buffer.
// The flush must run before any other command buffer is committed on this context so that Metal queue order keeps matching program order; after the flush, cmd_buf_last names that one buffer, so ggml_metal_synchronize waits on the graph plus all of its readbacks together instead of on whichever small trailing blit happened to be submitted last.
static void ggml_metal_flush_readbacks(ggml_metal_t ctx) {
    if (ctx->cmd_buf_rd == nil) {
        return;
    }

    [ctx->enc_rd endEncoding];
    [ctx->enc_rd release];
    ctx->enc_rd = nil;

    [ctx->cmd_buf_rd commit];

    if (__builtin_expect(ctx->cb_trace > 0, 0)) {
        ctx->cb_trace_rd_cb       = ctx->cmd_buf_rd;
        ctx->cb_trace_rd_commit_s = ggml_metal_now_sec();
        ctx->cb_trace_rd_n        = ctx->n_rd;
        ctx->cb_trace_rd_bytes    = ctx->n_rd_bytes;
    }

    [ctx->cmd_bufs_ext addObject:ctx->cmd_buf_rd];
    ctx->cmd_buf_last = ctx->cmd_buf_rd;

    // the creation retain and the array retain are both released in ggml_metal_synchronize

    ctx->cmd_buf_rd = nil;
    ctx->n_rd       = 0;
    ctx->n_rd_bytes = 0;
}

static double ggml_metal_cmd_buf_wait(ggml_metal_t ctx, id<MTLCommandBuffer> cmd_buf) {
    if (cmd_buf == nil) {
        return 0.0;
    }

    const double spin_budget_ms = (double) ctx->spin_wait_ns * 1e-6;
    const bool   should_spin    = ctx->use_spin_wait && ctx->spin_wait_ns > 0 &&
                                  (ctx->prev_wait_ms == 0.0 || ctx->prev_wait_ms <= spin_budget_ms);

    if (!should_spin) {
        const MTLCommandBufferStatus st = [cmd_buf status];
        if (st != MTLCommandBufferStatusCommitted && st != MTLCommandBufferStatusScheduled) {
            return 0.0;
        }
        const uint64_t t_start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cmd_buf waitUntilCompleted];
        return (double) (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_start) * 1e-6;
    }

    const SEL sel = @selector(status);
    Class cls = object_getClass(cmd_buf);
    if (__builtin_expect(cls != ctx->cb_status_cls, 0)) {
        ctx->cb_status_cls = cls;
        ctx->cb_status_fn  = (ggml_metal_cb_status_fn) [(NSObject *) cmd_buf methodForSelector:sel];
    }

    ggml_metal_cb_status_fn fn = ctx->cb_status_fn;
    if (__builtin_expect(fn == NULL, 0)) {
        const MTLCommandBufferStatus st = [cmd_buf status];
        if (st != MTLCommandBufferStatusCommitted && st != MTLCommandBufferStatusScheduled) {
            return 0.0;
        }
        const uint64_t t_start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cmd_buf waitUntilCompleted];
        return (double) (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_start) * 1e-6;
    }

    MTLCommandBufferStatus st = fn(cmd_buf, sel);
    if (st != MTLCommandBufferStatusCommitted && st != MTLCommandBufferStatusScheduled) {
        return 0.0;
    }

    const uint64_t t_start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uint32_t spins = 0;
    while ((st = fn(cmd_buf, sel)) == MTLCommandBufferStatusCommitted || st == MTLCommandBufferStatusScheduled) {
#if defined(__aarch64__)
        __builtin_arm_yield();
#endif
        if ((++spins & 4095u) == 0u) {
            if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_start >= ctx->spin_wait_ns) {
                [cmd_buf waitUntilCompleted];
                break;
            }
        }
    }

    return (double) (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t_start) * 1e-6;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    const bool do_trace = __builtin_expect(ctx->cb_trace > 0 && ctx->cb_trace_n_cbs > 0, 0);
    const double t_sync_enter = do_trace ? ggml_metal_now_sec() : 0.0;

    ggml_metal_flush_readbacks(ctx);

    const double t_wait_enter = do_trace ? ggml_metal_now_sec() : 0.0;

    const bool was_compute = ctx->has_compute_pending;
    ctx->has_compute_pending = false;

    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        const double wait_ms = ggml_metal_cmd_buf_wait(ctx, ctx->cmd_buf_last);
        ctx->cmd_buf_last = nil;

        if (was_compute) {
            ctx->prev_wait_ms = wait_ms;
            if (wait_ms > 250.0) {
                ctx->use_safe_chunk = true;
            } else if (wait_ms < 150.0) {
                ctx->use_safe_chunk = false;
            }
        }
    }

    const double t_wait_exit = do_trace ? ggml_metal_now_sec() : 0.0;

    if (do_trace) {
        const int n = ctx->cb_trace_n_cbs;
        double gpu_sum_ms = 0.0;
        double gap_sum_ms = 0.0;
        double gap_max_ms = 0.0;
        int    n_gaps     = 0;
        double init_sum_ms = 0.0;
        double enc_sum_ms  = 0.0;
        double cmt_sum_ms  = 0.0;
        double first_gs = 0.0, last_ge = 0.0, prev_ge = 0.0;

        for (int k = 0; k < n; ++k) {
            id<MTLCommandBuffer> cb = ctx->cb_trace_cbs[k];
            const double gs = [cb GPUStartTime];
            const double ge = [cb GPUEndTime];
            const double gd = (ge > gs) ? (ge - gs) * 1000.0 : 0.0;
            gpu_sum_ms += gd;
            init_sum_ms += (ctx->cb_trace_t_init[k] - ctx->cb_trace_t_start[k]) * 1000.0;
            enc_sum_ms  += (ctx->cb_trace_t_enc[k]  - ctx->cb_trace_t_init[k])  * 1000.0;
            cmt_sum_ms  += (ctx->cb_trace_t_commit[k] - ctx->cb_trace_t_enc[k]) * 1000.0;
            if (k == 0) {
                first_gs = gs;
            }
            if (ge > last_ge) {
                last_ge = ge;
            }
            if (prev_ge > 0.0 && gs > prev_ge) {
                const double gap = (gs - prev_ge) * 1000.0;
                gap_sum_ms += gap;
                if (gap > gap_max_ms) gap_max_ms = gap;
                n_gaps++;
            }
            if (ge > prev_ge) {
                prev_ge = ge;
            }
        }

        double rd_gpu_ms = 0.0, rd_gap_ms = 0.0, final_ge = last_ge;
        if (ctx->cb_trace_rd_cb != nil) {
            const double rgs = [ctx->cb_trace_rd_cb GPUStartTime];
            const double rge = [ctx->cb_trace_rd_cb GPUEndTime];
            rd_gpu_ms = (rge > rgs) ? (rge - rgs) * 1000.0 : 0.0;
            if (last_ge > 0.0 && rgs > last_ge) {
                rd_gap_ms = (rgs - last_ge) * 1000.0;
            }
            if (rge > final_ge) {
                final_ge = rge;
            }
        }

        const double gpu_span_ms     = (last_ge > first_gs) ? (last_ge - first_gs) * 1000.0 : 0.0;
        const double cb0_commit_ms   = (ctx->cb_trace_t_commit[0] - ctx->cb_trace_enter_s) * 1000.0;
        const double submit_to_gpu0  = (first_gs - ctx->cb_trace_t_commit[0]) * 1000.0;
        const double cpu_enc_all_ms  = (ctx->cb_trace_exit_s - ctx->cb_trace_enter_s) * 1000.0;
        const double flush_rd_ms     = (t_wait_enter - t_sync_enter) * 1000.0;
        const double sync_wait_ms    = (t_wait_exit - t_wait_enter) * 1000.0;
        const double wakeup_lag_ms   = (final_ge > 0.0) ? (t_wait_exit - final_ge) * 1000.0 : 0.0;
        const double wakeup_vs_comp  = (last_ge > 0.0) ? (t_wait_exit - last_ge) * 1000.0 : 0.0;
        const double metal_wall_ms   = (t_wait_exit - ctx->cb_trace_enter_s) * 1000.0;
        const double step_to_step_ms = (ctx->cb_trace_prev_sync_s > 0.0) ? (t_wait_exit - ctx->cb_trace_prev_sync_s) * 1000.0 : 0.0;

        ctx->cb_trace_calls++;
        fprintf(stderr,
            "[CB_TRACE] call=%d nodes=%d cbs=%d | wall=%.3f step=%.3f | gpu_span=%.3f gpu_sum=%.3f gaps=%.3f(n=%d,max=%.3f) | "
            "cb0_cmt=%.3f q_lat=%.3f enc_all=%.3f(init=%.3f,enc=%.3f,cmt=%.3f) | "
            "rd_flush=%.3f rd_gpu=%.3f(n=%d,%zuB,gap=%.3f) | wait=%.3f wake=%.3f(vs_comp=%.3f)\n",
            ctx->cb_trace_calls, ctx->cb_trace_n_nodes, n,
            metal_wall_ms, step_to_step_ms,
            gpu_span_ms, gpu_sum_ms, gap_sum_ms, n_gaps, gap_max_ms,
            cb0_commit_ms, submit_to_gpu0, cpu_enc_all_ms, init_sum_ms, enc_sum_ms, cmt_sum_ms,
            flush_rd_ms, rd_gpu_ms, ctx->cb_trace_rd_n, ctx->cb_trace_rd_bytes, rd_gap_ms,
            sync_wait_ms, wakeup_lag_ms, wakeup_vs_comp);

        if (ctx->cb_trace >= 2 && (ctx->cb_trace_calls == 6 || ctx->cb_trace_calls == 10 || ctx->cb_trace >= 3)) {
            double pge = 0.0;
            for (int k = 0; k < n; ++k) {
                id<MTLCommandBuffer> cb = ctx->cb_trace_cbs[k];
                const double gs = [cb GPUStartTime];
                const double ge = [cb GPUEndTime];
                const double ks = [cb kernelStartTime];
                const double ke = [cb kernelEndTime];
                const double gap = (pge > 0.0) ? (gs - pge) * 1000.0 : 0.0;
                fprintf(stderr,
                    "  cb[%2d] nodes=[%4d..%4d)(%4d) | cpu: init=%5.3f enc=%5.3f cmt=%5.3f @+%6.3f | "
                    "gpu: +%6.3f..+%6.3f dur=%6.3f gap=%6.3f (kern=%6.3f)\n",
                    k, ctx->cb_trace_i0[k], ctx->cb_trace_i1[k], ctx->cb_trace_i1[k] - ctx->cb_trace_i0[k],
                    (ctx->cb_trace_t_init[k] - ctx->cb_trace_t_start[k]) * 1000.0,
                    (ctx->cb_trace_t_enc[k]  - ctx->cb_trace_t_init[k])  * 1000.0,
                    (ctx->cb_trace_t_commit[k] - ctx->cb_trace_t_enc[k]) * 1000.0,
                    (ctx->cb_trace_t_commit[k] - ctx->cb_trace_enter_s)  * 1000.0,
                    (gs - ctx->cb_trace_enter_s) * 1000.0,
                    (ge - ctx->cb_trace_enter_s) * 1000.0,
                    (ge - gs) * 1000.0, gap, (ke - ks) * 1000.0);
                pge = ge;
            }
            if (ctx->cb_trace_rd_cb != nil) {
                const double rgs = [ctx->cb_trace_rd_cb GPUStartTime];
                const double rge = [ctx->cb_trace_rd_cb GPUEndTime];
                fprintf(stderr,
                    "  cb[RD] n=%d bytes=%zu | cmt @+%6.3f | gpu: +%6.3f..+%6.3f dur=%6.3f gap=%6.3f | sync_exit @+%6.3f\n",
                    ctx->cb_trace_rd_n, ctx->cb_trace_rd_bytes,
                    (ctx->cb_trace_rd_commit_s - ctx->cb_trace_enter_s) * 1000.0,
                    (rgs - ctx->cb_trace_enter_s) * 1000.0,
                    (rge - ctx->cb_trace_enter_s) * 1000.0,
                    (rge - rgs) * 1000.0, (pge > 0.0) ? (rgs - pge) * 1000.0 : 0.0,
                    (t_wait_exit - ctx->cb_trace_enter_s) * 1000.0);
            }
        }

        ctx->cb_trace_prev_sync_s = t_wait_exit;
        ctx->cb_trace_n_cbs       = 0;
        ctx->cb_trace_rd_cb       = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (__builtin_expect(status == MTLCommandBufferStatusCommitted || status == MTLCommandBufferStatusScheduled, 0)) {
                [cmd_buf waitUntilCompleted];
                status = [cmd_buf status];
            }
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (__builtin_expect(status == MTLCommandBufferStatusCommitted || status == MTLCommandBufferStatusScheduled, 0)) {
                [cmd_buf waitUntilCompleted];
                status = [cmd_buf status];
            }
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        ggml_metal_flush_readbacks(ctx);

        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // encode the copy into the context's coalesced readback command buffer instead of committing a dedicated buffer per readback.
        // The buffer is committed by ggml_metal_flush_readbacks before the next non-readback operation on this context (and at the latest by ggml_metal_synchronize), so ordering is preserved and callers still find their data after a synchronize.
        if (ctx->cmd_buf_rd == nil) {
            id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
            ctx->cmd_buf_rd = [[queue commandBuffer] retain];
            ctx->enc_rd     = [[ctx->cmd_buf_rd blitCommandEncoder] retain];
            ctx->n_rd       = 0;
            ctx->n_rd_bytes = 0;
        }

        [ctx->enc_rd copyFromBuffer:bid_src.metal
                       sourceOffset:bid_src.offs
                           toBuffer:buf_dst
                  destinationOffset:0
                               size:size];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        ctx->n_rd       += 1;
        ctx->n_rd_bytes += size;

        // bound the deferral window: flush large accumulations eagerly
        if (ctx->n_rd >= 256 || ctx->n_rd_bytes >= (size_t) 64 << 20) {
            ggml_metal_flush_readbacks(ctx);
        }
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        ggml_metal_flush_readbacks(ctx_src);
        if (ctx_dst != ctx_src) {
            ggml_metal_flush_readbacks(ctx_dst);
        }

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

#include <stdio.h>

typedef struct {
    char   key[96];
    double gpu_ms;
    double wall_ms;
    int    count;
} ggml_metal_prof_entry;

static enum ggml_status ggml_metal_graph_compute_profile(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
    ggml_metal_prof_entry entries[256];
    int n_entries = 0;
    double sum_gpu_ms = 0.0;
    double sum_wall_ms = 0.0;
    int total_dispatches = 0;

    @autoreleasepool {
        if (ctx->cmd_buf_last) {
            [ctx->cmd_buf_last waitUntilCompleted];
            ctx->cmd_buf_last = nil;
            ctx->has_compute_pending = false;
        }
        int i = 0;
        while (i < gf->n_nodes) {
            int step = ggml_metal_fusion_max(gf, i);
            int i1 = MIN(i + step, gf->n_nodes);

            struct ggml_tensor * node = gf->nodes[i];
            if (ggml_op_is_empty(node->op)) {
                i = i1;
                continue;
            }

            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];
            [cmd_buf enqueue];

            double t0 = CFAbsoluteTimeGetCurrent();
            ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i, i1,
                    ctx->use_concurrency, false, 0);
            int n_enc = 0;
            for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                const int res = ggml_metal_op_encode(ctx_op, idx);
                if (res == 0) break;
                n_enc++;
                idx += res - 1;
            }
            ggml_metal_op_free(ctx_op);
            [cmd_buf commit];
            [cmd_buf waitUntilCompleted];
            double wall_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
            double gpu_ms  = ([cmd_buf GPUEndTime] - [cmd_buf GPUStartTime]) * 1000.0;
            [cmd_buf release];

            if (n_enc > 0) {
                total_dispatches += n_enc;
                sum_gpu_ms += gpu_ms;
                sum_wall_ms += wall_ms;

                const char * op_name = ggml_op_name(node->op);
                const char * t0_name = node->src[0] ? ggml_type_name(node->src[0]->type) : "-";
                char key[96];
                snprintf(key, sizeof(key), "%s[%s] (f=%d,ne0=%lld,ne1=%lld)",
                         op_name, t0_name, i1 - i, (long long)node->ne[0], (long long)node->ne[1]);
                int found = -1;
                for (int e = 0; e < n_entries; ++e) {
                    if (strcmp(entries[e].key, key) == 0) { found = e; break; }
                }
                if (found < 0 && n_entries < 256) {
                    found = n_entries++;
                    strncpy(entries[found].key, key, sizeof(entries[found].key) - 1);
                    entries[found].key[sizeof(entries[found].key) - 1] = '\0';
                    entries[found].gpu_ms = 0.0;
                    entries[found].wall_ms = 0.0;
                    entries[found].count = 0;
                }
                if (found >= 0) {
                    entries[found].gpu_ms += gpu_ms;
                    entries[found].wall_ms += wall_ms;
                    entries[found].count += 1;
                }
            }
            i = i1;
        }
    }

    // sort descending by gpu_ms
    for (int a = 0; a < n_entries; ++a) {
        for (int b = a + 1; b < n_entries; ++b) {
            if (entries[b].gpu_ms > entries[a].gpu_ms) {
                ggml_metal_prof_entry tmp = entries[a];
                entries[a] = entries[b];
                entries[b] = tmp;
            }
        }
    }

    fprintf(stderr, "\n=== GGML_METAL_PROFILE (n_nodes=%d, dispatches=%d, sum_gpu=%.2f ms, sum_wall=%.2f ms) ===\n",
            gf->n_nodes, total_dispatches, sum_gpu_ms, sum_wall_ms);
    int limit = n_entries < 35 ? n_entries : 35;
    for (int e = 0; e < limit; ++e) {
        fprintf(stderr, "  %6.2f ms (%5.1f%%) | cnt=%4d | avg=%6.1f us | %s\n",
                entries[e].gpu_ms, sum_gpu_ms > 0 ? 100.0 * entries[e].gpu_ms / sum_gpu_ms : 0.0,
                entries[e].count, entries[e].gpu_ms * 1000.0 / entries[e].count, entries[e].key);
    }
    return GGML_STATUS_SUCCESS;
}

typedef struct {
    char   key[112];
    double gpu_ms;
    int    passes;
    int    dispatches;
} ggml_metal_prof_cb_entry;

typedef struct {
    uint64_t sig;
    int      calls;
    int      dumps;
    double   last_unsplit_ms;
    double   min_unsplit_ms;
    int      last_unsplit_dispatches;
} ggml_metal_prof_cb_shape;

typedef struct {
    const struct ggml_tensor * node;
    const struct ggml_tensor * node_last;
    int                        n_fuse;
    int                        n_disp;
    int                        csb_idx;
    int                        sample_off;
} ggml_metal_prof_cb_pass;

static uint64_t ggml_metal_graph_sig(const struct ggml_cgraph * gf) {
    uint64_t h = 14695981039346656037ULL;
    h ^= (uint64_t) gf->n_nodes; h *= 1099511628211ULL;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * n = gf->nodes[i];
        h ^= (uint64_t) n->op; h *= 1099511628211ULL;
        h ^= (uint64_t) n->ne[0]; h *= 1099511628211ULL;
        h ^= (uint64_t) n->ne[1]; h *= 1099511628211ULL;
        h ^= (uint64_t) n->ne[2]; h *= 1099511628211ULL;
        if (n->src[0]) { h ^= (uint64_t) n->src[0]->type; h *= 1099511628211ULL; }
    }
    return h;
}

static enum ggml_status ggml_metal_graph_compute_profile_cb(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    static ggml_metal_prof_cb_shape shapes[64];
    static int n_shapes = 0;
    static int cfg_warmup = -1;
    static int cfg_max_dumps = -1;

    if (cfg_warmup < 0) {
        const char * wv = getenv("GGML_METAL_PROFILE_CB_WARMUP");
        cfg_warmup = (wv && wv[0]) ? atoi(wv) : 5;
        const char * mv = getenv("GGML_METAL_PROFILE_CB_MAX");
        cfg_max_dumps = (mv && mv[0]) ? atoi(mv) : 1;
    }

    const uint64_t sig = ggml_metal_graph_sig(gf);
    ggml_metal_prof_cb_shape * sh = NULL;
    for (int i = 0; i < n_shapes; ++i) {
        if (shapes[i].sig == sig) { sh = &shapes[i]; break; }
    }
    if (!sh && n_shapes < 64) {
        sh = &shapes[n_shapes++];
        memset(sh, 0, sizeof(*sh));
        sh->sig = sig;
        sh->min_unsplit_ms = 1e30;
    }

    const int call_idx = sh ? sh->calls++ : 0;
    const bool do_sample = (call_idx >= cfg_warmup) && (cfg_max_dumps == 0 || !sh || sh->dumps < cfg_max_dumps);

    id<MTLDevice>       device = ggml_metal_device_get_obj(ctx->dev);
    id<MTLCommandQueue> queue  = ggml_metal_device_get_queue(ctx->dev);

    ggml_metal_device_rsets_keep_alive(ctx->dev);

    @autoreleasepool {
        if (ctx->cmd_buf_last) {
            [ctx->cmd_buf_last waitUntilCompleted];
            ctx->cmd_buf_last = nil;
            ctx->has_compute_pending = false;
        }

        if (!do_sample) {
            // Unsplit single-CB production run (exact steady-state GPU clock & concurrency reference)
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];
            [cmd_buf enqueue];

            ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, NULL, gf, ctx->finfo, 0, gf->n_nodes,
                    ctx->use_concurrency, false, 0);
            ggml_metal_encoder_t enc = ggml_metal_encoder_init(cmd_buf, ctx->use_concurrency);
            ggml_metal_op_set_encoder(ctx_op, enc);

            const int n_nodes = ggml_metal_op_n_nodes(ctx_op);
            for (int idx = 0; idx < n_nodes; ++idx) {
                const int res = ggml_metal_op_encode(ctx_op, idx);
                if (res == 0) break;
                idx += res - 1;
            }
            const int n_disp = ggml_metal_encoder_get_n_dispatches(enc);
            ggml_metal_op_free(ctx_op);

            [cmd_buf commit];
            [cmd_buf waitUntilCompleted];
            const MTLCommandBufferStatus status = [cmd_buf status];
            const double gpu_ms = ([cmd_buf GPUEndTime] - [cmd_buf GPUStartTime]) * 1000.0;
            [cmd_buf release];

            if (status != MTLCommandBufferStatusCompleted) {
                return GGML_STATUS_FAILED;
            }
            if (sh) {
                sh->last_unsplit_ms = gpu_ms;
                sh->last_unsplit_dispatches = n_disp;
                if (call_idx >= 1 && gpu_ms > 0.0 && gpu_ms < sh->min_unsplit_ms) {
                    sh->min_unsplit_ms = gpu_ms;
                }
            }
            return GGML_STATUS_SUCCESS;
        }

        if (sh) {
            sh->dumps++;
        }

        // Find timestamp counter set
        id<MTLCounterSet> ts_set = nil;
        for (id<MTLCounterSet> cs in [device counterSets]) {
            if ([[cs name] isEqualToString:MTLCommonCounterSetTimestamp]) {
                ts_set = cs;
                break;
            }
        }
        const bool can_sample = (ts_set != nil) && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary];

        // Apple7 enforces <= 32768 B (4096 timestamp samples = 2048 passes) per MTLCounterSampleBuffer
        const int MAX_SAMPLES_PER_CSB = 4096;
        const int MAX_CSBS = 16;
        id<MTLCounterSampleBuffer> csbs[MAX_CSBS];
        memset(csbs, 0, sizeof(csbs));
        int n_csbs = 0;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, NULL, gf, ctx->finfo, 0, gf->n_nodes,
                ctx->use_concurrency, false, 0);
        const int n_op_nodes = ggml_metal_op_n_nodes(ctx_op);

        ggml_metal_prof_cb_pass * passes = (ggml_metal_prof_cb_pass *) calloc(n_op_nodes + 1, sizeof(ggml_metal_prof_cb_pass));
        int n_passes = 0;
        int total_dispatches = 0;

        id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
        [cmd_buf retain];
        [cmd_buf enqueue];

        // Serialize passes with an MTLFence so Apple Silicon does not overlap independent compute passes
        // and double-count their GPU spans (unsplit_cb_gpu captures true concurrent production time!).
        id<MTLFence> fence = [device newFence];

        const double wall_t0 = CFAbsoluteTimeGetCurrent();

        for (int idx = 0; idx < n_op_nodes; ) {
            struct ggml_tensor * node = ggml_metal_op_node(ctx_op, idx);
            if (ggml_is_empty(node) || ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                idx += 1;
                continue;
            }

            void * csb_ptr = NULL;
            int csb_idx = -1;
            int sample_off = -1;

            if (can_sample) {
                const int sidx = 2 * n_passes;
                csb_idx = sidx / MAX_SAMPLES_PER_CSB;
                sample_off = sidx % MAX_SAMPLES_PER_CSB;
                if (csb_idx < MAX_CSBS) {
                    if (csbs[csb_idx] == nil) {
                        MTLCounterSampleBufferDescriptor * desc = [MTLCounterSampleBufferDescriptor new];
                        desc.counterSet  = ts_set;
                        desc.sampleCount = MAX_SAMPLES_PER_CSB;
                        desc.storageMode = MTLStorageModeShared;
                        NSError * err = nil;
                        csbs[csb_idx] = [device newCounterSampleBufferWithDescriptor:desc error:&err];
                        [desc release];
                        if (csbs[csb_idx] != nil) {
                            if (csb_idx + 1 > n_csbs) n_csbs = csb_idx + 1;
                        }
                    }
                    csb_ptr = (void *) csbs[csb_idx];
                }
            }

            // End previous pass encoder BEFORE creating the next encoder on the same command buffer
            ggml_metal_op_set_encoder(ctx_op, NULL);

            ggml_metal_encoder_t enc = ggml_metal_encoder_init_sampled(cmd_buf, ctx->use_concurrency,
                    csb_ptr, sample_off, sample_off + 1);
            if (fence != nil && n_passes > 0) {
                ggml_metal_encoder_wait_fence(enc, (void *) fence);
            }
            ggml_metal_op_set_encoder(ctx_op, enc);

            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }
            if (fence != nil) {
                ggml_metal_encoder_update_fence(enc, (void *) fence);
            }
            const int n_disp = ggml_metal_encoder_get_n_dispatches(enc);
            total_dispatches += n_disp;

            passes[n_passes].node       = node;
            passes[n_passes].node_last  = ggml_metal_op_node(ctx_op, idx + res - 1);
            passes[n_passes].n_fuse     = res;
            passes[n_passes].n_disp     = n_disp;
            passes[n_passes].csb_idx    = csb_ptr ? csb_idx : -1;
            passes[n_passes].sample_off = csb_ptr ? sample_off : -1;
            n_passes++;

            idx += res;
        }

        ggml_metal_op_free(ctx_op);
        if (fence != nil) {
            [fence release];
        }

        [cmd_buf commit];
        [cmd_buf waitUntilCompleted];
        const double wall_ms = (CFAbsoluteTimeGetCurrent() - wall_t0) * 1000.0;
        const MTLCommandBufferStatus status = [cmd_buf status];
        const double sampled_cb_ms = ([cmd_buf GPUEndTime] - [cmd_buf GPUStartTime]) * 1000.0;
        [cmd_buf release];

        if (status != MTLCommandBufferStatusCompleted) {
            for (int b = 0; b < n_csbs; ++b) { [csbs[b] release]; }
            free(passes);
            return GGML_STATUS_FAILED;
        }

        // Resolve counter sample buffers
        const MTLCounterResultTimestamp * resolved[MAX_CSBS];
        NSData * resolved_data[MAX_CSBS];
        memset(resolved, 0, sizeof(resolved));
        memset(resolved_data, 0, sizeof(resolved_data));

        for (int b = 0; b < n_csbs; ++b) {
            if (csbs[b] == nil) continue;
            const int remaining = 2 * n_passes - b * MAX_SAMPLES_PER_CSB;
            const int count = MIN(MAX_SAMPLES_PER_CSB, remaining);
            if (count > 0) {
                resolved_data[b] = [csbs[b] resolveCounterRange:NSMakeRange(0, count)];
                if (resolved_data[b] != nil) {
                    resolved[b] = (const MTLCounterResultTimestamp *) [resolved_data[b] bytes];
                }
            }
        }

        ggml_metal_prof_cb_entry entries[512];
        int n_entries = 0;
        ggml_metal_prof_cb_entry families[64];
        int n_families = 0;

        double sum_op_ms = 0.0;
        double sum_gap_ms = 0.0;
        double sum_ov_ms = 0.0;
        int n_gaps = 0;
        int n_ov = 0;
        int n_bad = 0;
        uint64_t first_ts = 0, last_ts = 0, prev_end = 0;

        for (int p = 0; p < n_passes; ++p) {
            const int b   = passes[p].csb_idx;
            const int off = passes[p].sample_off;
            double op_ms = 0.0;
            if (b >= 0 && resolved[b] != NULL) {
                const uint64_t t0 = resolved[b][off].timestamp;
                const uint64_t t1 = resolved[b][off + 1].timestamp;
                if (t0 != MTLCounterErrorValue && t1 != MTLCounterErrorValue && t1 >= t0) {
                    op_ms = (double)(t1 - t0) * 1e-6;
                    sum_op_ms += op_ms;
                    if (first_ts == 0) first_ts = t0;
                    if (t1 > last_ts) last_ts = t1;
                    if (prev_end != 0) {
                        if (t0 >= prev_end) {
                            sum_gap_ms += (double)(t0 - prev_end) * 1e-6;
                            n_gaps++;
                        } else {
                            sum_ov_ms += (double)(prev_end - t0) * 1e-6;
                            n_ov++;
                        }
                    }
                    if (t1 > prev_end) prev_end = t1;
                } else {
                    n_bad++;
                }
            }

            const struct ggml_tensor * node = passes[p].node;
            const struct ggml_tensor * last = passes[p].node_last ? passes[p].node_last : node;
            const char * op_name = ggml_op_name(node->op);
            const char * t0_name = node->src[0] ? ggml_type_name(node->src[0]->type) : "-";
            char key[112];
            if (passes[p].n_fuse > 1) {
                snprintf(key, sizeof(key), "%s..%s[%s] (f=%d,ne0=%lld,ne1=%lld,ne2=%lld)",
                         op_name, ggml_op_name(last->op), t0_name, passes[p].n_fuse,
                         (long long) last->ne[0], (long long) last->ne[1], (long long) last->ne[2]);
            } else {
                snprintf(key, sizeof(key), "%s[%s] (f=1,ne0=%lld,ne1=%lld,ne2=%lld)",
                         op_name, t0_name,
                         (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2]);
            }

            int found = -1;
            for (int e = 0; e < n_entries; ++e) {
                if (strcmp(entries[e].key, key) == 0) { found = e; break; }
            }
            if (found < 0 && n_entries < 512) {
                found = n_entries++;
                strncpy(entries[found].key, key, sizeof(entries[found].key) - 1);
                entries[found].key[sizeof(entries[found].key) - 1] = '\0';
                entries[found].gpu_ms = 0.0;
                entries[found].passes = 0;
                entries[found].dispatches = 0;
            }
            if (found >= 0) {
                entries[found].gpu_ms     += op_ms;
                entries[found].passes     += 1;
                entries[found].dispatches += passes[p].n_disp;
            }

            // Family aggregation by op name
            int ff = -1;
            for (int f = 0; f < n_families; ++f) {
                if (strcmp(families[f].key, op_name) == 0) { ff = f; break; }
            }
            if (ff < 0 && n_families < 64) {
                ff = n_families++;
                strncpy(families[ff].key, op_name, sizeof(families[ff].key) - 1);
                families[ff].key[sizeof(families[ff].key) - 1] = '\0';
                families[ff].gpu_ms = 0.0;
                families[ff].passes = 0;
                families[ff].dispatches = 0;
            }
            if (ff >= 0) {
                families[ff].gpu_ms     += op_ms;
                families[ff].passes     += 1;
                families[ff].dispatches += passes[p].n_disp;
            }
        }

        // Sort descending by gpu_ms
        for (int a = 0; a < n_entries; ++a) {
            for (int b = a + 1; b < n_entries; ++b) {
                if (entries[b].gpu_ms > entries[a].gpu_ms) {
                    ggml_metal_prof_cb_entry tmp = entries[a];
                    entries[a] = entries[b];
                    entries[b] = tmp;
                }
            }
        }
        for (int a = 0; a < n_families; ++a) {
            for (int b = a + 1; b < n_families; ++b) {
                if (families[b].gpu_ms > families[a].gpu_ms) {
                    ggml_metal_prof_cb_entry tmp = families[a];
                    families[a] = families[b];
                    families[b] = tmp;
                }
            }
        }

        const double span_ms = (last_ts > first_ts) ? (double)(last_ts - first_ts) * 1e-6 : 0.0;
        const double unsplit_last = sh ? sh->last_unsplit_ms : 0.0;
        const double unsplit_min  = (sh && sh->min_unsplit_ms < 1e29) ? sh->min_unsplit_ms : unsplit_last;
        const double true_bubble_ms = unsplit_last > 0.0 ? (unsplit_last - sum_op_ms) : 0.0;

        fprintf(stderr, "\n=== GGML_METAL_PROFILE_CB (call=%d, n_nodes=%d, passes=%d, dispatches=%d, bad_ts=%d) ===\n",
                call_idx, gf->n_nodes, n_passes, total_dispatches, n_bad);
        fprintf(stderr, "  unsplit_cb_gpu : last=%7.2f ms, min=%7.2f ms (true steady-state single-CB, disp=%d)\n",
                unsplit_last, unsplit_min, sh ? sh->last_unsplit_dispatches : total_dispatches);
        fprintf(stderr, "  sum_op_gpu     : %7.2f ms | net_bubble(unsplit-sum)=%6.2f ms (%5.1f%% of unsplit)\n",
                sum_op_ms, true_bubble_ms, unsplit_last > 0.0 ? 100.0 * true_bubble_ms / unsplit_last : 0.0);
        fprintf(stderr, "  sampled_cb_gpu : %7.2f ms (span=%7.2f ms, pass_gaps=%6.2f ms, avg_gap=%5.2f us, ov=%d/%.2f ms, wall=%7.2f ms)\n",
                sampled_cb_ms, span_ms, sum_gap_ms, n_gaps > 0 ? sum_gap_ms * 1000.0 / n_gaps : 0.0, n_ov, sum_ov_ms, wall_ms);

        fprintf(stderr, "  --- Top-25 Op Groups (by steady-state HW GPU timestamp) ---\n");
        int limit = n_entries < 25 ? n_entries : 25;
        for (int e = 0; e < limit; ++e) {
            fprintf(stderr, "  %6.2f ms (%5.1f%%) | p=%4d d=%4d | avg=%6.1f us | %s\n",
                    entries[e].gpu_ms, sum_op_ms > 0.0 ? 100.0 * entries[e].gpu_ms / sum_op_ms : 0.0,
                    entries[e].passes, entries[e].dispatches,
                    entries[e].passes > 0 ? entries[e].gpu_ms * 1000.0 / entries[e].passes : 0.0,
                    entries[e].key);
        }
        fprintf(stderr, "  --- Top-15 Op Families ---\n");
        int flim = n_families < 15 ? n_families : 15;
        for (int f = 0; f < flim; ++f) {
            fprintf(stderr, "  %6.2f ms (%5.1f%%) | p=%4d d=%4d | avg=%6.1f us | %s\n",
                    families[f].gpu_ms, sum_op_ms > 0.0 ? 100.0 * families[f].gpu_ms / sum_op_ms : 0.0,
                    families[f].passes, families[f].dispatches,
                    families[f].passes > 0 ? families[f].gpu_ms * 1000.0 / families[f].passes : 0.0,
                    families[f].key);
        }

        for (int b = 0; b < n_csbs; ++b) {
            if (csbs[b] != nil) [csbs[b] release];
        }
        free(passes);
    }

    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    ggml_metal_flush_readbacks(ctx);

    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    static int prof_cb_enabled = -1;
    if (prof_cb_enabled < 0) {
        const char * v = getenv("GGML_METAL_PROFILE_CB");
        prof_cb_enabled = (v != NULL && v[0] != '\0' && v[0] != '0') ? 1 : 0;
    }
    if (prof_cb_enabled) {
        return ggml_metal_graph_compute_profile_cb(ctx, gf);
    }

    static int prof_enabled = -1;
    if (prof_enabled < 0) {
        const char * v = getenv("GGML_METAL_PROFILE");
        prof_enabled = (v != NULL && v[0] != '\0' && v[0] != '0') ? 1 : 0;
    }
    if (prof_enabled) {
        return ggml_metal_graph_compute_profile(ctx, gf);
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
                ctx->has_compute_pending = false;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // with one command buffer thread (the default), encode the graph in geometrically ramped chunks and commit each
        // chunk as soon as it is encoded: a small head CB (256 nodes) gets the GPU started immediately, followed by
        // geometrically larger CBs (x4 ramp: 256, 1024, rest -> 3 CBs for Qwen4 5611-6980 nodes, 1 CB for <= 512 nodes)
        // so CPU encoding stays strictly ahead of GPU execution while eliminating ~19-25 inter-CB bubbles and redundant
        // ggml_metal_op_init work. opt out via GGML_METAL_N_NODES_CHUNK.
        if (n_cb == 1 && ctx->abort_callback == NULL && !use_capture) {
            bool safe_chunk = ctx->use_safe_chunk;
            if (ctx->n_nodes_chunk <= 0 && !safe_chunk && gf->n_nodes > 512) {
                for (int i = 0; i < gf->n_nodes; ++i) {
                    const struct ggml_tensor * node = gf->nodes[i];
                    if ((node->op == GGML_OP_MUL_MAT    && node->src[0] != NULL && ggml_is_quantized(node->src[0]->type) && node->ne[1] >= 128) ||
                        (node->op == GGML_OP_MUL_MAT_ID && node->ne[2] >= 128)) {
                        safe_chunk = true;
                        break;
                    }
                }
            }
            const int fixed_chunk = ctx->n_nodes_chunk > 0
                ? ctx->n_nodes_chunk
                : (safe_chunk && gf->n_nodes > 512 ? 256 : 0);
            const int max_cbs     = (fixed_chunk > 0 || gf->n_nodes <= 512) ? 1 : ctx->adaptive_cbs;
            int       chunk_sz    = ctx->adaptive_head;

            const bool do_trace = __builtin_expect(ctx->cb_trace > 0, 0);
            if (do_trace) {
                ctx->cb_trace_enter_s = ggml_metal_now_sec();
                ctx->cb_trace_n_nodes = gf->n_nodes;
                ctx->cb_trace_n_cbs   = 0;
                ctx->cb_trace_rd_cb   = nil;
            }

            int cb_idx = 0;
            for (int i0 = 0; i0 < gf->n_nodes; ++cb_idx) {
                const double t0 = do_trace ? ggml_metal_now_sec() : 0.0;
                int i1 = gf->n_nodes;

                if (fixed_chunk > 0) {
                    if (i0 + fixed_chunk < gf->n_nodes) {
                        const int target = i0 + fixed_chunk;
                        i1 = i0;
                        while (i1 < target) {
                            i1 += ggml_metal_fusion_max(gf, i1);
                        }
                        i1 = MIN(i1, gf->n_nodes);
                    }
                } else if (cb_idx + 1 < max_cbs) {
                    const int rem_nodes = gf->n_nodes - i0;
                    // absorb the remaining tail into one final CB once it fits within 1.5x the current ramped chunk
                    if (rem_nodes > chunk_sz + (chunk_sz >> 1)) {
                        const int target = MIN(i0 + chunk_sz, gf->n_nodes);
                        i1 = i0;
                        while (i1 < target) {
                            i1 += ggml_metal_fusion_max(gf, i1);
                        }
                        i1 = MIN(i1, gf->n_nodes);
                        chunk_sz = MIN(chunk_sz * 4, gf->n_nodes);
                    }
                }

                id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
                [cmd_buf retain];
                [cmd_buf enqueue];

                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,
                        ctx->use_concurrency, false, ctx->debug_graph);
                const double t1 = do_trace ? ggml_metal_now_sec() : 0.0;

                for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
                    const int res = ggml_metal_op_encode(ctx_op, idx);
                    if (res == 0) {
                        break;
                    }

                    idx += res - 1;
                }

                ggml_metal_op_free(ctx_op);
                const double t2 = do_trace ? ggml_metal_now_sec() : 0.0;

                [cmd_buf commit];
                const double t3 = do_trace ? ggml_metal_now_sec() : 0.0;

                if (do_trace && ctx->cb_trace_n_cbs < 128) {
                    const int k = ctx->cb_trace_n_cbs++;
                    ctx->cb_trace_cbs[k]      = cmd_buf;
                    ctx->cb_trace_i0[k]       = i0;
                    ctx->cb_trace_i1[k]       = i1;
                    ctx->cb_trace_t_start[k]  = t0;
                    ctx->cb_trace_t_init[k]   = t1;
                    ctx->cb_trace_t_enc[k]    = t2;
                    ctx->cb_trace_t_commit[k] = t3;
                }

                // checked and released by ggml_metal_synchronize
                [ctx->cmd_bufs_ext addObject:cmd_buf];

                ctx->cmd_buf_last = cmd_buf;

                i0 = i1;
            }

            if (gf->n_nodes > 0) {
                ctx->has_compute_pending = true;
            }

            if (do_trace) {
                ctx->cb_trace_exit_s = ggml_metal_now_sec();
            }

            return GGML_STATUS_SUCCESS;
        }

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        } else if (ctx->cmd_buf_last) {
            ctx->has_compute_pending = true;
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        ggml_metal_flush_readbacks(ctx);

        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        ggml_metal_flush_readbacks(ctx);

        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo)) {
        n_cb = 0;
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }

            idx += res - 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }
    });
}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
