#include "poodle-edit.h"

#include <cassert>
#include <cstdlib>

int main() {
    using edit = poodle_edit;
    assert(edit::apply("Replace 'ink' with 'tea'.\n\nink ink") == "tea tea");
    assert(edit::apply("Map \"red\" to \"blue\", 'cold' -> 'warm'\n\nred\ncold") == "blue\nwarm");
    assert(edit::apply("Use 'a' => 'aa'\n\naaa") == "aaaaaa");
    assert(edit::apply("'λ' → 'Ω'\n\nλ") == "Ω");
    assert(edit::apply("'word' to ''\n\nword-gone") == "-gone");
    assert(edit::apply("'a' with 'b'\n\nz").empty());
    assert(edit::apply("'' -> 'x'\n\naaa").empty());
    assert(edit::apply("'a' -> 'b'").empty());
    assert(edit::apply("plain\n\ntext").empty());
    assert(edit::apply("'a' -> 'aa'\n\n"+std::string(33000,'a')).empty());

    setenv("POODLE_POLICY", "4", 1);
    common_params_speculative spec;
    spec.draft.n_max = 7;
    spec.ngram_simple.size_m = 31;
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
    assert(!edit::enabled(spec));
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    for (const char * mode : {"4", "5", "6", "7"}) {
        setenv("POODLE_POLICY", mode, 1);
        assert(edit::enabled(spec));
    }
    spec.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    assert(!edit::enabled(spec));

    edit e = { 2, { 3, 4, 5, 6, 7 } };
    llama_tokens prompt = {1, 2}, result;
    common_speculative_draft_params dp = {};
    dp.prompt = &prompt;
    dp.result = &result;
    dp.id_last = 3;
    assert(!e.draft(dp, 2)); // non-greedy
    dp.temp = 0;
    assert(e.draft(dp, 2) && result == llama_tokens({4,5}));
    prompt.push_back(3);
    dp.id_last = 4;
    assert(e.draft(dp, 31) && result == llama_tokens({5,6,7}));
    prompt.back() = 10;
    assert(!e.draft(dp, 31)); // rejected prefix, same last token
    prompt.back() = 3;
    dp.id_last = 19;
    assert(!e.draft(dp, 31)); // rejected last token
    dp.id_last = 4;
    std::vector<std::vector<llama_token_data>> q;
    dp.result_q = &q;
    assert(!e.draft(dp, 31));
}
