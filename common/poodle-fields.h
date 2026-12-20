#pragma once

#include <nlohmann/json.hpp>
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

// Infer an ordered JSON fragment from a contiguous run of explicit assignments.
// Nothing here selects a tool, enforces a schema or supplies an absent value.
struct poodle_fields {
    using view = std::string_view;
    std::string spaced;
    std::string compact;

    static bool ident(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_' || c == '-';
    }

    static size_t skip(view s, size_t p) {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) { ++p; }
        return p;
    }

    // Find the end of one JSON literal without splitting at punctuation
    // inside quoted strings or containers. Only accept a validated literal.
    static size_t literal(view s, size_t p) {
        const size_t first = p;
        if (p == s.size()) { return p; }
        int depth = 0;
        bool quoted = false;
        if (s[p] == '"' || s[p] == '[' || s[p] == '{') {
            while (p < s.size() && p-first < 2048) {
                const char c = s[p++];
                if (quoted && c == '\\' && p < s.size()) { ++p; continue; }
                if (c == '"') { quoted = !quoted; }
                if (quoted) { continue; }
                if (c == '[' || c == '{') { ++depth; }
                if (c == ']' || c == '}') { --depth; }
                if (depth > 16 || depth < 0) { return first; }
                if (!depth) { break; }
            }
        } else {
            while (p < s.size() && p-first < 128 && (ident(s[p]) || s[p] == '.' || s[p] == '+')) { ++p; }
            if (p > first && s[p-1] == '.') { --p; }
        }
        if (p == first || (p < s.size() && (ident(s[p]) || (s[p] == '.'
                && p+1 < s.size() && ident(s[p+1]))))) { return first; }
        return nlohmann::json::accept(s.begin()+first, s.begin()+p) ? p : first;
    }

    void parse(view s) {
        spaced.clear();
        compact.clear();
        if (s.size() > 16384) { return; }
        std::vector<view> keys;
        size_t next = 0;
        for (size_t i = 0; i < s.size();) {
            if (!ident(s[i])) { ++i; continue; }
            const size_t begin = i;
            while (i < s.size() && ident(s[i])) { ++i; }
            const view key = s.substr(begin, i-begin);
            if (key.size() > 96) { continue; }
            const bool quoted = begin && s[begin-1] == '"' && i < s.size() && s[i] == '"';
            size_t p = skip(s, i+quoted);
            if (p < s.size() && (s[p] == '=' || s[p] == ':')) { ++p; }
            else if (p > i && s.substr(p, 3) == "is ") { p += 3; }
            else { continue; }
            p = skip(s, p);
            const size_t end = literal(s, p);
            if (p == end) { continue; }
            if (!keys.empty() && begin-quoted != next) {
                if (keys.size() >= 2) { break; }
                keys.clear();
                spaced.clear();
                compact.clear();
            }
            if (std::find(keys.begin(), keys.end(), key) != keys.end()) {
                spaced.clear();
                compact.clear();
                return;
            }
            const std::string value(s.substr(p, end-p));
            const std::string field = "\"" + std::string(key) + "\":";
            spaced += (keys.empty() ? "{" : ", ") + field + " " + value;
            compact += (keys.empty() ? "{" : ",") + field + value;
            keys.push_back(key);
            if (keys.size() == 32) { break; }
            i = end;
            next = skip(s, end);
            if (next < s.size() && (s[next] == ',' || s[next] == ';' || s[next] == '\n')) {
                ++next;
                while (next < s.size() && (s[next] == '\n' || s[next] == '\r')) { ++next; }
                next = skip(s, next);
            }
        }
        if (keys.size() < 2) { spaced.clear(); compact.clear(); return; }
        spaced += "}";
        compact += "}";
    }

    // The model supplies everything through the beginning of the first key.
    // Work only inside an open object, never inside a quoted string.
    std::string propose(view text) const {
        if (spaced.empty() || text.empty() || text.front() != '{' || text.size() > 8192) { return {}; }
        std::vector<size_t> opens;
        bool quoted = false;
        for (size_t i = 0; i < text.size(); ++i) {
            const char c = text[i];
            if (quoted && c == '\\') { ++i; continue; }
            if (c == '"') { quoted = !quoted; }
            if (quoted) { continue; }
            if (c == '{') { opens.push_back(i); }
            if (c == '}' && !opens.empty()) { opens.pop_back(); }
        }
        if (opens.empty() || opens.size() > 8) { return {}; }
        const auto start = opens.back();
        const auto suffix = text.substr(start);
        if (suffix.size() < 3) { return {}; }
        const bool tight = text.find("\":") != view::npos && text.find("\": ") == view::npos;
        const view fragment = tight ? compact : spaced;
        if (fragment.substr(0, suffix.size()) != suffix) { return {}; }
        return std::string(text.substr(0, start)) + std::string(fragment) + std::string(opens.size()-1, '}');
    }
};
