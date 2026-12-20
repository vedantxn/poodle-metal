#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

int main() {
    ggml_time_init();
    auto * ctx = ggml_init({4*1024*1024,nullptr,false});
    auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, 2560, 64);
    auto * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2560, 3);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    auto * y = ggml_poodle_project(ctx,w,x,ids);
    auto * best = ggml_argmax(ctx,y);
    auto * mapped = ggml_get_rows(ctx,ggml_reshape_2d(ctx,ids,1,4),best);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,mapped);
    std::mt19937 rng(79);
    std::normal_distribution<float> random;
    std::vector<float> weights(64*2560);
    for (auto & value : weights) { value = random(rng); }
    size_t bytes = ggml_quantize_chunk(w->type, weights.data(), w->data, 0, 64, 2560, nullptr);
    GGML_ASSERT(bytes == ggml_nbytes(w));
    auto * hidden = (float *) x->data;
    for (int i=0; i<2560*3; ++i) { hidden[i] = random(rng); }
    // Use the same graph twice with disjoint token lists.
    for (int offset : {0,1}) {
        const int32_t select[] = {offset, 5+offset, 35+offset, 62+offset};
        std::copy_n(select, 4, (int32_t *) ids->data);
        GGML_ASSERT(ggml_graph_compute_with_ctx(ctx,graph,2) == GGML_STATUS_SUCCESS);
        for (int j=0; j<3; ++j) {
            float scores[4] = {};
            for (int i=0; i<4; ++i) {
                float f[2560];
                ggml_get_type_traits(w->type)->to_float((char *)w->data+w->nb[1]*select[i],f,2560);
                scores[i] = std::inner_product(f,f+2560,hidden+j*2560,0.0);
                GGML_ASSERT(std::abs(scores[i] - ((float *)y->data)[j*4+i]) < 0.001);
            }
            GGML_ASSERT(((int32_t *)mapped->data)[j]==select[std::max_element(scores,scores+4)-scores]);
        }
    }
    ggml_free(ctx);
    ggml_quantize_free();
}
