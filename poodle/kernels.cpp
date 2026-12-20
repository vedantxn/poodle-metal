// Single-operation Metal measurements on the actual GGUF weights. Compare with
// independent double accumulation over dequantized rows, never synthetic speedups.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <string>

static bool run(ggml_backend_t backend, gguf_context * file, FILE * fp, const char * tensor, int n, int take) {
    const auto id = gguf_find_tensor(file, tensor);
    GGML_ASSERT(id >= 0);
    const auto dims = gguf_get_tensor_ne(file, id);
    const auto type = gguf_get_tensor_type(file, id);
    int k = dims[0], m = dims[1], rows = take ? take : m;
    auto * ctx = ggml_init({2*1024*1024, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * w = ggml_new_tensor_2d(ctx, type, k, m);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    auto * y = take ? ggml_poodle_project(ctx, w, x, ids) : ggml_mul_mat(ctx, w, x);
    ggml_build_forward_expand(graph, y);
    // Amortize command buffer submission on the smaller FFN matrices.
    const int copies = getenv("POODLE_GROUP") && m < 20000 && !take ? 12 : 1;
    for (int i = 1; i < copies; ++i) {
        ggml_build_forward_expand(graph, ggml_mul_mat(ctx, w, x));
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer && ggml_backend_supports_op(backend, y));

    GGML_ASSERT(!fseeko(fp, gguf_get_data_offset(file)+gguf_get_tensor_offset(file, id), SEEK_SET));
    std::vector<char> weights(ggml_nbytes(w));
    GGML_ASSERT(fread(weights.data(), 1, weights.size(), fp) == weights.size());
    const char * mode = std::getenv("POODLE_MMA");
    if (mode && std::atoi(mode) == 3 && !take && n >= 2) {
        GGML_ASSERT(m%8 == 0 && k%256 == 0 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K));
        ggml_set_name(w, "poodle_interleave8");
        const size_t bytes = ggml_type_size(type);
        std::vector<char> packed(weights.size());
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < k/256; ++j) {
                const size_t source = i*w->nb[1] + j*bytes;
                const size_t dest   = (i/8)*8*w->nb[1] + (8*j + i%8)*bytes;
                std::memcpy(packed.data()+dest, weights.data()+source, bytes);
            }
        }
        ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    } else {
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    }
    std::mt19937 rng(742);
    std::normal_distribution<float> normal;
    std::vector<float> data(k*n);
    for (int i = 0; i < k*n; ++i) { data[i] = normal(rng); }
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    std::vector<int32_t> select(m);
    std::iota(select.begin(), select.end(), 0);
    if (take) {
        std::shuffle(select.begin(), select.end(), rng);
        select.resize(take);
        std::sort(select.begin(), select.end());
        ggml_backend_tensor_set(ids, select.data(), 0, ggml_nbytes(ids));
    }
    std::vector<double> ms;
    for (int i = -3; i < 15; ++i) {
        auto start = ggml_time_us();
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        if (i >= 0) { ms.push_back((ggml_time_us()-start)/(1000.*copies)); }
    }
    std::sort(ms.begin(), ms.end());
    double err = 0, sum = 0, peak = 0;
    std::vector<float> f(k);
    std::vector<float> computed(rows*n);
    ggml_backend_tensor_get(y, computed.data(), 0, ggml_nbytes(y));
    // Optional full-output comparison between two separate Metal dispatches.
    if (const char * dir = std::getenv("POODLE_DUMP_DIR")) {
        const std::string path = std::string(dir) + "/" + tensor + "-" +
                                 std::to_string(n) + "-" + std::to_string(take) + ".bin";
        FILE * raw = std::fopen(path.c_str(), "wbx");
        GGML_ASSERT(raw);
        GGML_ASSERT(std::fwrite(computed.data(), 1, ggml_nbytes(y), raw) == ggml_nbytes(y));
        GGML_ASSERT(std::fclose(raw) == 0);
    }
    // Check a fixed sample spanning the matrix, including both boundaries.
    int checks = std::min(rows, 1024);
    for (int t = 0; t < checks; ++t) {
        int i = (int64_t) t*(rows-1)/(checks-1);
        ggml_get_type_traits(type)->to_float(weights.data() + select[i]*w->nb[1], f.data(), k);
        for (int j = 0; j < n; ++j) {
            double expected = 0;
            for (int p = 0; p < k; ++p) { expected += (double) f[p] * data[j*k+p]; }
            const double delta = expected - computed[j*rows+i];
            err += delta*delta;
            sum += expected*expected;
            peak = std::max(peak, std::abs(delta));
        }
    }
    const double rel = std::sqrt(err/sum);
    printf("%s,%s,%d,%d,%d,%.3f,%.3f,%.8g,%.8g\n",tensor,ggml_type_name(type),n,rows,take!=0,
           ms[7],rows*w->nb[1]/(ms[7]*1e6),rel,peak);
    fflush(stdout);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return std::isfinite(rel) && rel < 0.002;
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc==2);
    auto backend = ggml_backend_metal_init();
    auto * file = gguf_init_from_file(argv[1], {true,nullptr});
    FILE * fp = fopen(argv[1],"rb");
    GGML_ASSERT(backend && file && fp);
    bool good = true;
    puts("tensor,type,positions,rows,indexed,median_ms,weight_GBs,rel_l2,max_abs");
    if (getenv("POODLE_WIDE")) {
        for (auto * tensor : {"blk.0.ffn_up.weight", "blk.0.ffn_down.weight"}) {
            for (int n : {23, 32, 64}) {
                good &= run(backend, file, fp, tensor, n, 0);
            }
        }
        for (int n : {4, 8, 16}) {
            good &= run(backend, file, fp, "token_embd.weight", n, 32768);
        }
        fclose(fp);
        gguf_free(file);
        ggml_backend_free(backend);
        return good ? 0 : 1;
    }
    for (auto * tensor : {"blk.0.ffn_up.weight","blk.0.ffn_down.weight","token_embd.weight"}) {
        for (int n : {1,2,4,8,16}) {
            if (getenv("POODLE_EIGHT") && n != 8) { continue; }
            good &= run(backend, file, fp, tensor, n, 0);
        }
    }
    for (int n : {1,8,16}) {
        if (getenv("POODLE_GROUP")) { break; }
        for (int take : {4096,8192,16384,32768}) {
            good &= run(backend, file, fp, "token_embd.weight", n, take);
        }
    }
    fclose(fp);
    gguf_free(file);
    ggml_backend_free(backend);
    return good ? 0 : 1;
}
