#include "poodle.h"

#include <cassert>
#include <cstdlib>

struct llama_vocab {};
struct llama_context {};

static llama_tokens scores;
bool llama_poodle_shortlist(llama_context *, const llama_tokens & ids) {
    scores = ids;
    return !ids.empty();
}

int32_t llama_vocab_n_tokens(const llama_vocab *) { return 248320; }
bool llama_vocab_is_control(const llama_vocab *, llama_token id) { return id == 41005; }

const char * llama_vocab_get_text(const llama_vocab *, llama_token id) {
    switch (id) {
        case 41000: return "airport";
        case 41001: return "\xC4\xA0" "airport";
        case 41002: return "_airport";
        case 41003: return "airplane";
        case 41004: return "]}";
        case 41005: return "_airplane";
        default: return "";
    }
}

int main() {
    setenv("POODLE_K", "32768", 1);
    setenv("POODLE_STATIC", "0", 1);
    llama_vocab vocab;
    llama_context ctx;
    for (const char * mode : {"4", "5", "6", "7"}) {
        setenv("POODLE_POLICY", mode, 1);
        poodle_draft draft;
        draft.index_forms(&vocab);
        llama_tokens prompt = {41001, 41001};
        common_speculative_draft_params dp = {};
        dp.prompt = &prompt;
        dp.drafting = true;
        dp.id_last = 41003;
        draft.prepare(&ctx, dp, true);
        const auto has = [](int id) { return std::binary_search(scores.begin(), scores.end(), id); };
        assert(scores.size() == 32768 && std::is_sorted(scores.begin(), scores.end()));
        assert(std::adjacent_find(scores.begin(), scores.end()) == scores.end());
        assert(has(41001) && has(41003) && !has(41005));
        assert(has(41000) == (*mode != '4') && has(41002) == (*mode != '4'));
        assert(has(41004) == (*mode == '6'));
        assert(has(248046) && has(248319));
        draft.reset();
        prompt.clear();
        dp.id_last = 0;
        draft.prepare(&ctx, dp, true);
        for (int id = 41000; id <= 41003; ++id) { assert(!has(id)); }
        draft.prepare(&ctx, dp, false);
        assert(scores.empty());
    }
}
