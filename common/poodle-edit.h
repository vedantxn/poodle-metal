#pragma once

#include "speculative.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <string_view>

// A proposer for literal edits. A quoted span followed by a connector and
// another quoted span is a hint, never a constraint on the target model.
struct poodle_edit {
    size_t prefix = 0;
    llama_tokens candidate;

    static bool enabled(const common_params_speculative & spec) {
        const char * policy = std::getenv("POODLE_POLICY");
        const std::string_view mode = policy ? policy : "";
        if ((mode != "4" && mode != "5" && mode != "6" && mode != "7") ||
                spec.ngram_simple.size_m < 7 || spec.ngram_simple.size_m > 63 || spec.draft.n_max != 7) {
            return false;
        }
        // CLI parsing appends requested types to the default NONE entry.
        bool lookup = false, neural = false;
        for (auto type : spec.types) {
            switch (type) {
                case COMMON_SPECULATIVE_TYPE_NONE:         break;
                case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: lookup = true; break;
                case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: neural = true; break;
                default: return false;
            }
        }
        return lookup && neural;
    }

    static std::string apply(std::string_view request) {
        using view = std::string_view;
        constexpr size_t limit = 65536;
        const auto split = request.find("\n\n");
        if (split == view::npos || split > 4096 || request.size() > limit) {
            return {};
        }
        const view header = request.substr(0, split);
        std::string body(request.substr(split+2));
        size_t edits = 0;
        for (size_t i = 0; i < header.size(); ++i) {
            const char q = header[i];
            if (q != '\'' && q != '"' && q != '`') {
                continue;
            }
            const size_t end = header.find(q, i+1);
            if (end == view::npos || end == i+1) {
                continue;
            }
            const view from = header.substr(i+1, end-i-1);
            for (const view join : {" with ", " to ", " -> ", " => ", " → "}) {
                const size_t start = end+1+join.size();
                if (start >= header.size() || header.substr(end+1, join.size()) != join || header[start] != q) {
                    continue;
                }
                const size_t tail = header.find(q, start+1);
                if (tail == view::npos || ++edits > 16) {
                    return {};
                }
                const view to = header.substr(start+1, tail-start-1);
                // Build a fresh string to avoid repeatedly moving large suffixes.
                std::string out;
                size_t last = 0;
                for (size_t pos = body.find(from); pos != std::string::npos; pos = body.find(from, last)) {
                    out.append(body, last, pos-last);
                    out.append(to);
                    last = pos+from.size();
                    if (out.size() > limit) {
                        return {};
                    }
                }
                if (!last || out.size() + body.size()-last > limit) {
                    return {};
                }
                out.append(body, last);
                body.swap(out);
                i = tail;
                break;
            }
        }
        return edits ? body : std::string{};
    }

    void begin(llama_context * ctx, const llama_tokens & prompt, std::string * source = nullptr) {
        prefix = prompt.size();
        candidate.clear();
        if (!ctx || prompt.size() > 16384) {
            return;
        }
        const std::string text = common_detokenize(ctx, prompt, true);
        std::string_view request(text);
        const std::string_view role = "<|im_start|>user\n";
        const size_t start = request.rfind(role);
        if (start != std::string_view::npos) {
            request.remove_prefix(start + role.size());
            request = request.substr(0, request.find("<|im_end|>"));
        }
        if (source && request.size() <= 16384) { source->assign(request); }
        const auto proposal = apply(request);
        if (!proposal.empty()) {
            candidate = common_tokenize(ctx, proposal, false, false);
        }
    }

    // Only speculate from an exact generated prefix, including the newest
    // sampled token. The ordinary verifier supplies the correction or EOS.
    bool draft(const common_speculative_draft_params & dp, size_t window) const {
        if (candidate.empty() || dp.result_q || dp.temp > 0 || dp.prompt->size() < prefix) {
            return false;
        }
        const size_t pos = dp.prompt->size()-prefix;
        if (pos+1 >= candidate.size() || candidate[pos] != dp.id_last ||
                !std::equal(dp.prompt->begin()+prefix, dp.prompt->end(), candidate.begin())) {
            return false;
        }
        const size_t n = std::min(window, candidate.size()-pos-1);
        dp.result->assign(candidate.begin()+pos+1, candidate.begin()+pos+1+n);
        return true;
    }
};
