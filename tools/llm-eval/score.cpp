// Asks a language model how well each candidate word continues a text, and which words it expects next.
//
// stdin:  one JSON object per line: {"context": "...", "words": ["...", ...]}
// stdout: the same lines with {"lp": {word: log-probability}, "next": [most likely next words]}
// usage:  score <model.gguf> [gpu layers] [text put in front of every context]
//
// The log-probability is that of the word *and of its ending there*: without the second half "the" would
// win over "then" merely for being its beginning. The context is computed once and shared by all
// candidates, which is what makes this affordable on a phone as well.
#include "llama.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>
using json = nlohmann::json;

static const int MAX_SEQ = 33; // the context and 32 candidates at a time

struct Model {
    llama_model * model; const llama_vocab * vocab; llama_context * ctx; llama_batch_ext * batch; int n_vocab;
    std::vector<std::string> piece; std::vector<char> ends_word;

    std::vector<llama_token> tokenize(const std::string & text, bool special) const {
        std::vector<llama_token> out(text.size() + 8);
        int n = llama_tokenize(vocab, text.data(), text.size(), out.data(), out.size(), special, false);
        if (n < 0) { std::cerr << "cannot tokenize\n"; exit(1); }
        out.resize(n);
        return out;
    }
    int add(int seq, llama_token token, llama_pos pos) {
        int i = llama_batch_ext_add_token(batch, seq, token);
        if (i < 0) { std::cerr << "batch error " << i << "\n"; exit(1); }
        llama_batch_ext_set_pos(batch, i, &pos);
        return i;
    }
    void run() {
        int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (r != 0) { std::cerr << "decode error " << r << "\n"; exit(1); }
    }
    std::vector<float> logprobs(int i) const {
        const float * l = llama_get_logits_ith(ctx, i);
        if (!l) { std::cerr << "no logits for " << i << "\n"; exit(1); }
        float top = *std::max_element(l, l + n_vocab);
        double sum = 0;
        for (int t = 0; t < n_vocab; t++) sum += std::exp((double) l[t] - top);
        float norm = top + std::log(sum);
        std::vector<float> out(n_vocab);
        for (int t = 0; t < n_vocab; t++) out[t] = l[t] - norm;
        return out;
    }
    float ending(const std::vector<float> & lp) const {
        double p = 0;
        for (int t = 0; t < n_vocab; t++) if (ends_word[t]) p += std::exp((double) lp[t]);
        return std::log(std::max(p, 1e-12));
    }
};

static bool is_word_byte(unsigned char c) { return std::isalnum(c) || c == '\'' || c >= 0x80; }

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) std::cerr << text; }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = argc > 2 ? std::atoi(argv[2]) : 99;
    const std::string prefix = argc > 3 ? argv[3] : "";
    Model m;
    m.model = llama_model_load_from_file(argv[1], mp);
    if (!m.model) return 1;
    m.vocab = llama_model_get_vocab(m.model);
    m.n_vocab = llama_vocab_n_tokens(m.vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = MAX_SEQ; cp.kv_unified = true;
    m.ctx = llama_init_from_model(m.model, cp);
    if (!m.ctx) return 1;
    m.batch = llama_batch_ext_init(m.ctx);
    for (int t = 0; t < m.n_vocab; t++) {
        char buf[256];
        int n = llama_token_to_piece(m.vocab, t, buf, sizeof buf, 0, false);
        m.piece.emplace_back(buf, std::max(n, 0));
        // Special tokens come out empty: the end of the text ends a word too.
        m.ends_word.push_back(m.piece.back().empty() || !is_word_byte(m.piece.back()[0]));
    }
    llama_memory_t mem = llama_get_memory(m.ctx);

    double ms_context = 0, ms_words = 0; long n_lines = 0, n_context = 0, n_word_tokens = 0;
    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (std::string line; std::getline(std::cin, line);) {
        json in = json::parse(line);
        const std::string context = in["context"];
        double t0 = now();
        llama_memory_clear(mem, false);
        auto ctx_tokens = m.tokenize(prefix + context, true);
        if (ctx_tokens.empty()) ctx_tokens.push_back(llama_vocab_bos(m.vocab) >= 0 ? llama_vocab_bos(m.vocab) : m.tokenize("\n", false)[0]);
        const int n_ctx = ctx_tokens.size();
        llama_batch_ext_clear(m.batch);
        int last = 0;
        for (int i = 0; i < n_ctx; i++) last = m.add(0, ctx_tokens[i], i);
        llama_batch_ext_set_output_logits(m.batch, last, true);
        m.run();
        const auto first = m.logprobs(last);
        double t1 = now();

        // A word at the very start has no space in front of it; everywhere else it does.
        const std::string gap = (prefix + context).empty() || (prefix + context).back() == '\n' ? "" : " ";
        json lp = json::object();
        std::vector<std::string> words = in["words"];
        for (size_t from = 0; from < words.size(); from += MAX_SEQ - 1) {
            size_t to = std::min(words.size(), from + MAX_SEQ - 1);
            llama_batch_ext_clear(m.batch);
            std::vector<std::vector<llama_token>> tokens; std::vector<std::vector<int>> at;
            for (size_t w = from; w < to; w++) {
                int seq = 1 + w - from;
                llama_memory_seq_rm(mem, seq, -1, -1);
                llama_memory_seq_cp(mem, 0, seq, -1, -1);
                tokens.push_back(m.tokenize(gap + words[w], false)); at.emplace_back();
                for (size_t i = 0; i < tokens.back().size(); i++) {
                    int idx = m.add(seq, tokens.back()[i], n_ctx + i);
                    llama_batch_ext_set_output_logits(m.batch, idx, true);
                    at.back().push_back(idx); n_word_tokens++;
                }
            }
            m.run();
            for (size_t w = from; w < to; w++) {
                auto & tk = tokens[w - from]; double sum = first[tk[0]];
                for (size_t i = 0; i < tk.size(); i++) {
                    auto l = m.logprobs(at[w - from][i]);
                    sum += i + 1 < tk.size() ? l[tk[i + 1]] : m.ending(l);
                }
                lp[words[w]] = sum;
            }
        }
        double t2 = now();
        ms_context += t1 - t0; ms_words += t2 - t1; n_lines++; n_context += n_ctx;

        // The next word, whole: the most likely first pieces, each finished the most likely way.
        struct Path { std::string text; double lp; llama_token token; bool done; };
        std::vector<int> order(m.n_vocab);
        for (int t = 0; t < m.n_vocab; t++) order[t] = t;
        std::partial_sort(order.begin(), order.begin() + 200, order.end(), [&](int a, int b) { return first[a] > first[b]; });
        std::vector<Path> paths;
        for (int k = 0; k < 200 && paths.size() < 12; k++) {
            std::string p = m.piece[order[k]];
            if (!gap.empty()) { if (p.empty() || p[0] != ' ') continue; p = p.substr(1); }
            if (p.empty() || !std::all_of(p.begin(), p.end(), [](unsigned char c) { return is_word_byte(c); })) continue;
            paths.push_back({p, first[order[k]], order[k], false});
        }
        for (size_t s = 0; s < paths.size(); s++) { llama_memory_seq_rm(mem, s + 1, -1, -1); llama_memory_seq_cp(mem, 0, s + 1, -1, -1); }
        for (int step = 0; step < 6; step++) {
            llama_batch_ext_clear(m.batch);
            std::vector<int> at(paths.size(), -1); bool any = false;
            for (size_t s = 0; s < paths.size(); s++) if (!paths[s].done) {
                at[s] = m.add(s + 1, paths[s].token, n_ctx + step); any = true;
                llama_batch_ext_set_output_logits(m.batch, at[s], true);
            }
            if (!any) break;
            m.run();
            for (size_t s = 0; s < paths.size(); s++) if (at[s] >= 0) {
                auto l = m.logprobs(at[s]); float end = m.ending(l);
                int best = -1;
                for (int t = 0; t < m.n_vocab; t++) if (!m.ends_word[t] && (best < 0 || l[t] > l[best])) best = t;
                if (end >= l[best]) { paths[s].lp += end; paths[s].done = true; }
                else { paths[s].lp += l[best]; paths[s].text += m.piece[best]; paths[s].token = best; }
            }
        }
        std::map<std::string, double> merged;
        for (auto & p : paths) if (p.done) merged[p.text] = std::max(merged.count(p.text) ? merged[p.text] : -1e9, p.lp);
        std::vector<std::pair<double, std::string>> ranked;
        for (auto & [w, l] : merged) ranked.push_back({-l, w});
        std::sort(ranked.begin(), ranked.end());
        json next = json::array();
        for (size_t i = 0; i < ranked.size() && i < 5; i++) next.push_back(ranked[i].second);
        // A predicted word may end in the middle of a character, which JSON cannot hold.
        std::cout << json{{"context", context}, {"lp", lp}, {"next", next}}.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    }
    std::cerr << "contexts " << n_lines << ", tokens per context " << (double) n_context / n_lines
              << ", candidate tokens per context " << (double) n_word_tokens / n_lines
              << ", ms per context " << ms_context / n_lines << ", ms for the candidates " << ms_words / n_lines << "\n";
}
