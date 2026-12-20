#pragma once

#include "speculative.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string_view>
#include <unordered_map>
#include <vector>

// Local, request-scoped shortlist. No learned data, cross-request state, or
// access to the reference answer. Vocab rank is a cheap prior for common BPEs.
struct poodle_draft {
    int initial = 0;
    int width = 0;
    bool fixed = false;
    bool adapt = false;
    bool cost_policy = false;
    bool trace = false;
    int poor = 0;
    int good = 0;
    bool active = false;
    std::vector<llama_token> ids;
    std::vector<uint8_t> seen;

    using neighbors = std::array<llama_token, 3>;
    std::vector<neighbors> alternatives;
    std::vector<llama_token> punctuation;

    // GPT-style BPEs can encode the same word with or without a leading
    // space or an identifier separator. Index these forms once per model.
    static int strip_prefix(std::string_view & text) {
        if (text.substr(0, 2) == "\xC4\xA0") {
            text.remove_prefix(2);
            return 1;
        }
        if (!text.empty() && text.front() == '_') {
            text.remove_prefix(1);
            return 2;
        }
        return 0;
    }

    void index_forms(const llama_vocab * vocab) {
        const int policy = setting("POODLE_POLICY");
        if ((policy != 5 && policy != 6 && policy != 7) || !initial || fixed || !vocab ||
                llama_vocab_n_tokens(vocab) != (int) seen.size()) {
            return;
        }
        std::unordered_map<std::string_view, neighbors> groups;
        groups.reserve(seen.size());
        for (int id = 0; id < 248000; ++id) {
            if (llama_vocab_is_control(vocab, id)) { continue; }
            std::string_view word(llama_vocab_get_text(vocab, id));
            const int kind = strip_prefix(word);
            if (word.empty() || word.size() > 64) { continue; }
            if (policy == 6 && word.size() <= 4 && std::all_of(word.begin(), word.end(), [](unsigned char ch) {
                return (ch >= 33 && ch <= 47) || (ch >= 58 && ch <= 64) ||
                       (ch >= 91 && ch <= 96) || (ch >= 123 && ch <= 126);
            })) {
                punctuation.push_back(id);
            }
            auto entry = groups.try_emplace(word, neighbors{-1, -1, -1});
            entry.first->second[kind] = id;
        }
        alternatives.assign(seen.size(), neighbors{-1, -1, -1});
        for (const auto & entry : groups) {
            const auto & forms = entry.second;
            for (auto id : forms) {
                if (id >= 0) { alternatives[id] = forms; }
            }
        }
    }

    static int setting(const char * name) {
        const char * value = std::getenv(name);
        return value ? std::atoi(value) : 0;
    }

    poodle_draft() {
        const int k = setting("POODLE_K");
        if (k == 4096 || k == 8192 || k == 16384 || k == 32768) {
            initial = width = k;
            seen.resize(248320);
            ids.reserve(32768);
        }
        fixed = setting("POODLE_STATIC") == 1;
        cost_policy = setting("POODLE_POLICY") == 1;
        adapt = cost_policy || setting("POODLE_ADAPT") == 1;
        trace = setting("POODLE_TRACE") == 1;
    }

    void reset() {
        width = initial;
        poor = good = 0;
    }

    void feedback(int kept, int tried) {
        if (!initial || fixed || !adapt || !tried) {
            return;
        }
        poor = kept*3 < tried ? poor+1 : 0;
        good = kept*4 >= tried*3 ? good+1 : 0;
        if (poor >= 2) {
            width = width >= 32768 ? 0 : width*2;
            poor = 0;
        } else if (good >= 3) {
            width = width ? std::max(initial, width/2) : 32768;
            good = 0;
        }
    }

    void prepare(llama_context * ctx, const common_speculative_draft_params & dp, bool eligible) {
        if (!initial || !ctx) {
            return;
        }
        if (!width || !eligible || dp.result_q || !dp.drafting) {
            if (active) {
                llama_poodle_shortlist(ctx, {});
                active = false;
            }
            return;
        }
        if (fixed && active) {
            return;
        }
        for (auto id : ids) {
            seen[id] = 0;
        }
        ids.clear();
        auto add = [&](llama_token id) {
            if (id >= 0 && (size_t) id < seen.size() && !seen[id] && (int) ids.size() < width) {
                ids.push_back(id);
                seen[id] = 1;
            }
        };
        // Include delimiters and special tokens even in the static control.
        for (int i = 248000; i < 248320; ++i) {
            add(i);
        }
        const size_t first_context = ids.size();
        if (!fixed) {
            add(dp.id_last);
            for (auto it = dp.prompt->rbegin(); it != dp.prompt->rend() && (int) ids.size() < width/2; ++it) {
                add(*it);
            }
        }
        if (!alternatives.empty()) {
            const size_t stop = ids.size();
            // Expand only actual context tokens. Reserve at least a quarter
            // of the shortlist for the vocabulary rank prior and punctuation.
            for (size_t i = first_context; i < stop && (int) ids.size() < width*3/4; ++i) {
                for (auto form : alternatives[ids[i]]) { add(form); }
            }
            for (auto id : punctuation) { add(id); }
        }
        // Preserve roughly sequential weight access even for dynamic lists.
        const auto prefix = ids.size();
        for (int i = 0; (int) ids.size() < width; ++i) {
            add(i);
        }
        std::sort(ids.begin(), ids.begin()+prefix);
        std::inplace_merge(ids.begin(), ids.begin()+prefix, ids.end());
        active = llama_poodle_shortlist(ctx, ids);
    }
};

// Per implementation, per request. The moving cost includes synchronization,
// rejected positions and target replay. Cold estimates are M4 development data.
struct poodle_policy {
    int cooldown = 0;
    int bad = 0;
    int count = 0;
    int offered = 0;
    int64_t begin_us = 0;
    int64_t drafted_us = 0;
    double us_per_token = 0;
    double acceptance = 0;
    double draft_cost = 0;
    double verify_cost = 0;

    // Conditional survival by depth. Positions after the first rejection
    // are unobserved. Counting them as failures biases long proposals.
    std::array<double, 15> seen = {};
    std::array<double, 15> hits = {};
    std::array<double, 3> costs = {};
    double rollback = 0;

    int choose(int maximum, bool lookup) const {
        if (count < 2) {
            return std::min(maximum, 7);
        }
        // Compare expected committed tokens per microsecond including the
        // correction. Always probe again after one ordinary decoding step.
        if (!lookup && hits[0] < 0.1 && us_per_token > 32000.) {
            return 0;
        }
        double best = lookup ? 0. : 1./32000.;
        int selected = 0;
        double prefix = 1, expected = 1;
        for (int i = 0; i < std::min(15, maximum); ++i) {
            const double prior = lookup ? 0.96 : (i < 3 ? 0.79 : 0.70);
            const double continuation = (hits[i] + 1.5*prior)/(seen[i] + 1.5);
            prefix *= continuation;
            expected += prefix;
            if (i != 2 && i != 6 && i != 14) {
                continue;
            }
            const int j = i == 2 ? 0 : (i == 6 ? 1 : 2);
            // Observed wall times include rejection and replay of the
            // preceding block. Use a cold estimate for untried shapes.
            const double cold = (lookup ? 0. : draft_cost) + (j == 0 ? 48500 : j == 1 ? 55500 : 82400)
                                + 1200*rollback;
            const double us = costs[j] > 0 ? costs[j] : cold;
            const double rate = expected/us;
            if (rate > best) {
                selected = i + 1;
                best = rate;
            }
        }
        return selected;
    }


    bool skip() {
        if (cooldown <= 0) {
            return false;
        }
        --cooldown;
        return true;
    }

    int limit(int max, bool mtp) const {
        if (mtp) {
            return bad ? std::min(max, 2) : max;
        }
        // 8 and 16 verification positions include the leading target token.
        // The 8-position kernel wins over irregular batch sizes on M4.
        if (count >= 2 && acceptance > 0.89 && max >= 15 && us_per_token < 11000 &&
            verify_cost > draft_cost) {
            return 15;
        }
        return std::min(max, 7);
    }

    void update(int kept, int64_t now, bool lookup, bool adapt, bool learn = false) {
        if (!offered) {
            return;
        }
        const double rate = double(kept)/offered;
        const double cost = double(now - begin_us)/(1+kept);
        const double alpha = count ? 0.4 : 1.0;
        auto observe = [alpha](double & mean, double value) { mean += alpha*(value-mean); };
        observe(acceptance, rate);
        observe(us_per_token, cost);
        observe(draft_cost, drafted_us-begin_us);
        observe(verify_cost, now-drafted_us);
        ++count;
        if (learn) {
            for (int i = 0; i < 15; ++i) {
                seen[i] = 0.8*seen[i] + (i < offered && i <= kept);
                hits[i] = 0.8*hits[i] + (i < kept);
            }
            observe(rollback, 1 - rate);
            const int j = offered <= 3 ? 0 : (offered <= 7 ? 1 : 2);
            const double elapsed = now - begin_us;
            costs[j] = costs[j] > 0 ? 0.7*costs[j] + 0.3*elapsed : elapsed;
            if (lookup && kept < 2) {
                cooldown = 2;
            }
        } else if (adapt) {
            // Compare the measured cost per committed token with normal decode.
            // Use hysteresis so one mismatch does not cause permanent fallback.
            const double baseline = 32000.0;
            const bool losing = us_per_token > baseline && rate < 0.35;
            bad = losing ? bad+1 : 0;
            if (bad >= 2 || (lookup && kept < 2)) {
                cooldown = lookup ? 3 : 2;
                bad = 0;
            }
        }
        offered = 0;
    }
};
