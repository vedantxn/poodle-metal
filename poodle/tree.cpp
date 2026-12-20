// Native two-path verification experiment for hybrid attention + delta-net.
// Prefix and proposals come from a captured development request. No reference
// continuation is visible to the path selector. Each trial starts from scratch.
#include "llama.h"
#include "ggml.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;
using tokens = std::vector<llama_token>;

struct verifier {
    llama_context * ctx;
    llama_memory_t memory;
    llama_batch_ext * batch;
    int vocab;

    void add(int seq, int pos, int id, bool output) {
        int i = llama_batch_ext_add_token(batch, seq, id);
        GGML_ASSERT(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos));
        GGML_ASSERT(llama_batch_ext_set_output_logits(batch, i, output));
    }

    void run() {
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        llama_synchronize(ctx);
        llama_batch_ext_clear(batch);
    }

    int best(int row) {
        auto * p = llama_get_logits_ith(ctx, row);
        GGML_ASSERT(p);
        return int(std::max_element(p, p+vocab)-p);
    }

    void prefill(const tokens & prefix) {
        llama_memory_clear(memory, false);
        for (int i = 0; i < (int) prefix.size(); ++i) {
            add(0, i, prefix[i], i+1 == (int) prefix.size());
        }
        run();
    }

    json check(const tokens & prefix, tokens a, tokens b, int width, int paths) {
        int pos = (int) prefix.size();
        prefill(prefix);
        const int64_t begin = ggml_time_us();
        if (paths == 2) {
            llama_memory_seq_cp(memory, 0, 1, -1, -1);
        }
        for (int s = 0; s < paths; ++s) {
            for (int j = 0; j < width; ++j) {
                add(s, pos+j, s ? b[j] : a[j], true);
            }
        }
        run();
        const int64_t verify = ggml_time_us()-begin;
        tokens out;
        int seq = 0;
        for (int s = 0; s < paths; ++s) {
            tokens candidate;
            for (int j = 0; j < width; ++j) {
                candidate.push_back(best(s*width+j));
                if (j+1 == width || candidate.back() != (s ? b : a)[j+1]) { break; }
            }
            if (candidate.size() > out.size()) {
                out = candidate;
                seq = s;
            }
        }
        // Retain only committed inputs. The correction or bonus is pending.
        const int end = pos + (int) out.size();
        GGML_ASSERT(llama_memory_seq_rm(memory, seq, end, -1));
        if (paths == 2) {
            GGML_ASSERT(llama_memory_seq_rm(memory, 1-seq, -1, -1));
        }
        GGML_ASSERT(llama_memory_seq_pos_max(memory, seq) == end-1);
        const int64_t commit = ggml_time_us()-begin;
        add(seq, end, out.back(), true);
        run();
        const int next = best(0);
        // Independently replay the winning branch without its sibling. Check
        // the target choices inside it and the next token after rollback.
        prefill(prefix);
        for (int j = 0; j < width; ++j) { add(0, pos+j, seq ? b[j] : a[j], true); }
        run();
        bool match = true;
        for (int j = 0; j < (int) out.size(); ++j) { match &= best(j) == out[j]; }
        GGML_ASSERT(llama_memory_seq_rm(memory, 0, end, -1));
        add(0, end, out.back(), true);
        run();
        return {{"width", width}, {"paths", paths}, {"commit_us", commit}, {"verify_us", verify},
            {"accepted", out.size()-1}, {"chosen",seq}, {"tokens",out}, {"replay",match}, {"next",next==best(0)}};
    }
};

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    GGML_ASSERT(model);
    auto * vocab = llama_model_get_vocab(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_seq_max = 2;
    cp.n_rs_seq = 7;
    cp.n_batch = cp.n_ubatch = 512;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    GGML_ASSERT(ctx && llama_n_rs_seq(ctx) == 7);
    verifier v{ctx, llama_get_memory(ctx), llama_batch_ext_init(ctx), llama_vocab_n_tokens(vocab)};
    std::string line;
    int trial = 0;
    while (std::getline(std::cin,line)) {
        const auto row = json::parse(line);
        const std::string text = row.at("prompt");
        tokens prefix(512);
        int n = llama_tokenize(vocab, text.data(), text.size(), prefix.data(), prefix.size(), true, true);
        GGML_ASSERT(n > 0);
        prefix.resize(n);
        tokens prior = row.at("prior");
        prefix.insert(prefix.end(), prior.begin(), prior.end());
        GGML_ASSERT((int)prefix.size() == row.at("pos").get<int>());
        tokens a = row.at("a");
        tokens alternatives = row.at("b");
        std::vector<double> gaps = row.at("gap");
        GGML_ASSERT(a.size() == 7 && alternatives.size() == 7 && gaps.size() == 7);
        a.insert(a.begin(), row.at("anchor").get<int>());
        for (int mode : {0,1,2}) {
            const int config = (trial + mode)%3;
            const int width = config == 1 ? 4 : 8;
            const int split = std::min_element(gaps.begin(), gaps.begin()+width-1) - gaps.begin();
            tokens b = a;
            b[split+1] = alternatives[split];
            auto stats = v.check(prefix,a,b,width,config == 0 ? 1 : 2);
            stats["trial"] = trial;
            stats["case"] = row.at("case");
            stats["split"] = split;
            std::cout << stats.dump() << std::endl;
        }
        ++trial;
    }
    llama_batch_ext_free(v.batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
