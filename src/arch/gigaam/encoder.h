// arch/gigaam/encoder.h - GigaAM Conformer encoder graph builder.

#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "transcribe.h"

#include <string>
#include <utility>
#include <vector>

struct ggml_context;
struct ggml_tensor;
struct ggml_cgraph;

namespace transcribe::gigaam {

struct GigaamHParams;
struct GigaamWeights;

struct EncoderDumps {
    ggml_tensor *              pre_encode_out = nullptr;
    ggml_tensor *              pos_emb        = nullptr;
    ggml_tensor *              block0_out     = nullptr;
    ggml_tensor *              mid_block_out  = nullptr;
    ggml_tensor *              last_block_out = nullptr;
    ggml_tensor *              final_out      = nullptr;
    // Pre-final-transpose tensor, ne=[d_model, T_enc, 1]. PyTorch
    // equivalent shape (1, T_enc, d_model). This is what the RNN-T /
    // CTC head consumes for decode and what the reference dumps as
    // `rnnt.encoded`. final_out (post-transpose) is what gets compared
    // against the reference `enc.out` dump; it is built only when debug
    // dumps are enabled (null otherwise).
    ggml_tensor *              rnnt_encoded   = nullptr;
    int                        mid_block_idx  = -1;
    int                        last_block_idx = -1;
    std::vector<ggml_tensor *> all_block_outs;
    // Block-0 sub-step taps (batch-drift localization).
    ggml_tensor *              block0_after_attn = nullptr;
    ggml_tensor *              block0_after_conv = nullptr;
    // Zapformer stage outputs before the frame unstacking, ne=[ds * d_model,
    // T_pad / ds, 1] = PyTorch ZapformerStack output (1, T_pad / ds, ds * D).
    // Dumped as `enc.stage.<s>.out`; empty for the Conformer encoder.
    std::vector<ggml_tensor *> zap_stage_outs;
};

struct EncoderBuild {
    ggml_tensor * mel_in = nullptr;
    // Graph root: `enc.out` when debug dumps are enabled, else `rnnt.encoded`.
    ggml_tensor * out    = nullptr;

    // Variable-length offline batch masks. All null for single-shot and
    // same-length batches; allocated only when build_encoder_graph is
    // called with batch_var_len && n_batch > 1, and filled host-side by
    // the driver after the compute buffer is allocated.
    //
    //   attn_pad_mask_in   ne=[T_enc, 1, 1, B] f32, 0 on real keys / -INF
    //                      on padded keys. Added onto the attention score
    //                      matrix (forces the manual SDPA path) so a real
    //                      query never attends another utterance's tail.
    //   conv_pad_mask_in   ne=[T_enc, 1, B, 1] f32, 1 on real frames / 0 on
    //                      padded. Zeros padded frames before each block's
    //                      depthwise conv (conf::conv_module's conv_pad_mask).
    //   pre_encode_mask_s{1,2}_in  ne=[T_stage, 1, B] f32 (masked
    //                      subsampling) — one per conv-relu stage, zeroing
    //                      the padded time region so the next stride-2 conv
    //                      cannot leak padding into a real boundary frame.
    ggml_tensor * attn_pad_mask_in      = nullptr;
    ggml_tensor * conv_pad_mask_in      = nullptr;
    ggml_tensor * pre_encode_mask_s1_in = nullptr;  // after conv0 relu
    ggml_tensor * pre_encode_mask_s2_in = nullptr;  // after conv2 relu

    // Zapformer odd-length tail masks (non-null only when T_orig is not
    // divisible by max downsampling factor).
    ggml_tensor * zap_valid_mask_in = nullptr;  // [1, T_pad, 1] f32: 1 real / 0 pad
    ggml_tensor * zap_attn_mask_in  = nullptr;  // [T_pad, 1, 1, 1] f32: 0 real / -INF pad
    ggml_tensor * zap_language_in   = nullptr;  // [1] i32: row in the language embedding table
    int           zap_T_orig        = 0;
    // Zapformer RoPE as one block-diagonal rotation per position, ne=[qdim,
    // qdim, T_pad] f32 (a ggml_mul_mat src0); filled host-side by
    // fill_zapformer_rope_tables after the compute buffer is allocated.
    ggml_tensor * zap_rope_in       = nullptr;

    EncoderDumps  dumps{};
    ggml_cgraph * graph = nullptr;
};

// Build a fresh encoder forward graph.
//
// n_batch: utterances packed along the encoder batch axis (B at the
// activation's ne[2]). 1 is the single-shot path and is byte-identical to
// the pre-batch graph. > 1 (offline transcribe_run_batch) makes mel_in
// ne=[n_mel_frames, n_mels, n_batch] and `out` ne=[d_model, T_enc, n_batch].
// batch_var_len: when true and n_batch > 1, allocate the variable-length
// masks above and wire them into the pre-encode + every block. The driver
// fills them from per-utterance lengths. Same-length batches leave it false
// and stay mask-free (bit-identical to single-shot per utterance).
EncoderBuild build_encoder_graph(ggml_context *        compute_ctx,
                                 const GigaamWeights & weights,
                                 const GigaamHParams & hp,
                                 int                   n_mel_frames,
                                 ggml_type             kv_type       = GGML_TYPE_COUNT,
                                 const char *          backend_name  = "",
                                 int                   n_batch       = 1,
                                 bool                  batch_var_len = false);

// Fill eb's Zapformer RoPE rotations (no-op for Conformer graphs): rotation t
// turns the adjacent lanes (2i, 2i + 1) by the cos/sin of the reference's
// angle, rounded through F16 as the GigaAM-v4 checkpoint stores them.
void fill_zapformer_rope_tables(const EncoderBuild & eb, const GigaamHParams & hp);


// ---------------------------------------------------------------------------
// Native Zapformer streaming encoder (GigaAM-v4 dual-mode, 160/320/640 ms).
// ---------------------------------------------------------------------------

struct ZapformerStreamConfig {
    int chunk        = 8;   // encoder frames per chunk (4=160ms, 8=320ms, 16=640ms)
    int left_context = 32;  // attention history frames
    int window_left  = 32;  // attention window left (-1 = unlimited)
    int window_right = 0;   // attention window right (-1 = unlimited)
};

struct ZapformerStreamStageInputs {
    ggml_tensor * query_positions = nullptr;  // I32 [n]
    ggml_tensor * key_positions   = nullptr;  // I32 [history]
    ggml_tensor * attn_mask       = nullptr;  // F32 [history, n, 1, 1]
    ggml_tensor * mean_weights    = nullptr;  // F32 [history, n] (conv stages only)
    ggml_tensor * valid           = nullptr;  // F32 [1, n, 1] (conv stages only)
    ggml_tensor * future[2]       = { nullptr, nullptr };  // F32 [1, n, 1] (conv stages only)
};

struct ZapformerStreamGraph {
    ZapformerStreamConfig config{};
    ggml_context *        cache_ctx = nullptr;
    ggml_backend_buffer_t cache_buf = nullptr;
    ggml_context *        graph_ctx = nullptr;
    ggml_cgraph *         graph     = nullptr;
    ggml_gallocr_t        allocr    = nullptr;

    ggml_tensor * mel_in            = nullptr;  // F32 [n_mels, 4*chunk, 1, 1]
    ggml_tensor * frontend_valid[3] = { nullptr, nullptr, nullptr };  // F32 [1, T_lvl, 1, 1]
    ggml_tensor * valid             = nullptr;  // F32 [1, chunk, 1]
    ggml_tensor * language_in       = nullptr;  // I32 [1] (optional)
    ggml_tensor * encoded           = nullptr;  // F32 [d_model, chunk, 1]

    std::vector<ZapformerStreamStageInputs> stages;
    std::vector<ggml_tensor *>              caches;

    bool is_built() const noexcept { return graph != nullptr && allocr != nullptr && encoded != nullptr; }
    void destroy() noexcept;
};

transcribe_status build_zapformer_stream_graph(const GigaamWeights &         weights,
                                               const GigaamHParams &         hp,
                                               const ZapformerStreamConfig & sc,
                                               ggml_backend_t                backend,
                                               const char *                  backend_name,
                                               ZapformerStreamGraph &        out);

void reset_zapformer_stream_caches(ZapformerStreamGraph & g);

void write_zapformer_stream_inputs(const ZapformerStreamGraph & g,
                                   const GigaamHParams &        hp,
                                   int64_t                      position,
                                   int64_t                      mel_frames,
                                   int32_t                      language_slot);

}  // namespace transcribe::gigaam
