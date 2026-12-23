#include "word_model.h"

#include "llama.h"
#include "softmax.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <map>
#include <stdexcept>

namespace {

constexpr int CANDIDATES = 32;           // scored at once, each as a sequence of its own
constexpr llama_seq_id TEXT = 0;         // the text before the cursor; the candidates are 1..CANDIDATES
constexpr llama_seq_id HINT = CANDIDATES + 1;
constexpr int BATCH = 512;

// How many bytes the character at [i] takes if it can be part of a word, 0 if it cannot, and -1 if the text
// ends in the middle of it (a token may be a single byte of a character).
//
// Only Latin letters count, which is what the languages of this keyboard's owner are written in. Without
// that, a multilingual model finishes "Hause" with a Hindi full stop and offers Chinese to a German.
int wordCharacter(const std::string & text, size_t i) {
    const auto c = (unsigned char) text[i];
    if (c < 0x80) return std::isalnum(c) || c == '\'' ? 1 : 0;
    if (c < 0xC0) return -1;                                  // the rest of a character that began earlier
    const int length = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    if (i + length > text.size()) return -1;
    if (length == 2) {
        const int code = (c & 0x1F) << 6 | ((unsigned char) text[i + 1] & 0x3F);
        return code >= 0xC0 && code < 0x250 && code != 0xD7 && code != 0xF7 ? 2 : 0;
    }
    const auto second = (unsigned char) text[i + 1], third = (unsigned char) text[i + 2];
    if (length == 3 && c == 0xE1 && second >= 0xB8 && second <= 0xBB) return 3;   // Latin Extended Additional
    if (length == 3 && c == 0xE2 && second == 0x80 && third == 0x99) return 3;    // a typographic apostrophe
    return 0;
}

bool isWord(const std::string & text) {
    for (size_t i = 0; i < text.size();) {
        const int length = wordCharacter(text, i);
        if (length <= 0) return false;
        i += length;
    }
    return !text.empty();
}

void fail(const std::string & what) { throw std::runtime_error(what); }

} // namespace

struct WordModel::Impl {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t memory = nullptr;
    int vocabSize = 0;
    std::string hint;
    std::vector<std::string> pieces;
    std::vector<float> endsWord;

    std::vector<llama_token> hintTokens;
    std::vector<llama_token> tokens;     // what sequence TEXT holds
    std::vector<float> next;             // the model's output after it, kept because every call needs it
    Softmax nextSoftmax {};
    bool atStart = true;                 // nothing before the cursor, or a line break
    bool addsSpace = false;              // the tokenizer puts a space in front of whatever it is given

    ~Impl() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    std::vector<llama_token> tokenize(const std::string & text, bool start) const {
        std::vector<llama_token> out(text.size() + 8);
        const int n = llama_tokenize(vocab, text.data(), (int) text.size(), out.data(), (int) out.size(), start, false);
        if (n < 0) fail("the text cannot be tokenized");
        out.resize(n);
        return out;
    }

    int add(llama_seq_id seq, llama_token token, llama_pos pos, bool output) {
        const int i = llama_batch_ext_add_token(batch, seq, token);
        if (i < 0) fail("the batch is full");
        llama_batch_ext_set_pos(batch, i, &pos);
        if (output) llama_batch_ext_set_output_logits(batch, i, true);
        return i;
    }

    void run() {
        const int r = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (r != 0) fail("the model failed with code " + std::to_string(r));
    }

    const float * output(int i) {
        const float * logits = llama_get_logits_ith(ctx, i);
        if (!logits) fail("the model gave no output");
        return logits;
    }

    // Appends tokens[from..] to a sequence; returns the output after the last one.
    const float * append(llama_seq_id seq, const std::vector<llama_token> & all, size_t from) {
        int last = 0;
        for (size_t at = from; at < all.size(); at += BATCH) {
            llama_batch_ext_clear(batch);
            const size_t to = std::min(all.size(), at + BATCH);
            for (size_t i = at; i < to; i++) last = add(seq, all[i], (llama_pos) i, i + 1 == all.size());
            run();
        }
        return output(last);
    }

    void fork(llama_seq_id seq) {
        llama_memory_seq_rm(memory, seq, -1, -1);
        llama_memory_seq_cp(memory, TEXT, seq, -1, -1);
    }
};

WordModel::WordModel(const WordModelParams & params) : impl(new Impl) {
    Impl & m = *impl;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = params.gpu || params.device ? 999 : 0;
    ggml_backend_dev_t devices[] = { params.device, nullptr };
    if (params.device) mp.devices = devices;
    // Left to itself, llama.cpp copies the file into memory when the device cannot use it in place, and with it
    // what stays on the CPU: two of Gemma's three gigabytes are tables of which a word needs a few rows. Read
    // from the file instead, they take only what is used, and the system can have that back.
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON; // and the largest table row by row, without reading ahead
    m.model = llama_model_load_from_file(params.path.c_str(), mp);
    if (!m.model) fail("the model file cannot be loaded");
    m.vocab = llama_model_get_vocab(m.model);
    m.vocabSize = llama_vocab_n_tokens(m.vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = params.contextTokens;
    cp.n_batch = BATCH;
    cp.n_ubatch = BATCH;
    cp.n_seq_max = CANDIDATES + 2;
    cp.kv_unified = true;                // the candidates share the text instead of holding copies of it
    cp.n_threads = params.threads;
    cp.n_threads_batch = params.threads;
    m.ctx = llama_init_from_model(m.model, cp);
    if (!m.ctx) fail("not enough memory for the model");
    m.memory = llama_get_memory(m.ctx);
    m.batch = llama_batch_ext_init(m.ctx);

    m.pieces.reserve(m.vocabSize);
    m.endsWord.reserve(m.vocabSize);
    for (int t = 0; t < m.vocabSize; t++) {
        char buffer[256];
        const int n = llama_token_to_piece(m.vocab, t, buffer, sizeof buffer, 0, false);
        m.pieces.emplace_back(buffer, std::max(n, 0));
        // Special tokens come out empty: the end of the text ends a word too.
        m.endsWord.push_back(m.pieces.back().empty() || wordCharacter(m.pieces.back(), 0) == 0 ? 1.0f : 0.0f);
    }

    const auto probe = m.tokenize("a", false);
    m.addsSpace = !probe.empty() && !m.pieces[probe[0]].empty() && m.pieces[probe[0]][0] == ' ';

    m.hint = params.hint;
    if (!m.hint.empty()) {
        m.hintTokens = m.tokenize(m.hint, true);
        m.append(HINT, m.hintTokens, 0);
    }
    setContext("");
}

WordModel::~WordModel() = default;

int WordModel::contextLength() const { return (int) impl->tokens.size(); }

void WordModel::setContext(const std::string & text) {
    Impl & m = *impl;
    const std::string whole = m.hint + text;
    auto tokens = m.tokenize(whole, true);
    if (tokens.empty()) tokens = m.tokenize("\n", false);
    if (tokens == m.tokens) return;

    const auto startsWith = [&](const std::vector<llama_token> & head) {
        return !head.empty() && head.size() < tokens.size() && std::equal(head.begin(), head.end(), tokens.begin());
    };
    size_t from = 0;
    if (startsWith(m.tokens)) {
        from = m.tokens.size();
    } else {
        // Not every model can take back a part of what it read, so go back to where the hint ended.
        llama_memory_seq_rm(m.memory, TEXT, -1, -1);
        if (startsWith(m.hintTokens)) {
            llama_memory_seq_cp(m.memory, HINT, TEXT, -1, -1);
            from = m.hintTokens.size();
        }
    }
    m.tokens.clear();                    // should the model fail now, nothing half-read is trusted
    const float * logits = m.append(TEXT, tokens, from);
    m.next.assign(logits, logits + m.vocabSize);
    m.nextSoftmax = softmax(m.next.data(), m.endsWord.data(), m.vocabSize);
    m.tokens = std::move(tokens);
    m.atStart = whole.empty() || whole.back() == '\n';
}

bool WordModel::atStart() const { return impl->atStart; }

std::vector<int> WordModel::firstPieces(const std::vector<std::string> & words, bool atStart) const {
    const Impl & m = *impl;
    std::vector<int> out;
    out.reserve(words.size());
    for (const auto & word : words) {
        const auto tokens = m.tokenize((atStart || m.addsSpace ? "" : " ") + word, false);
        out.push_back(tokens.empty() ? -1 : tokens[0]);
    }
    return out;
}

std::vector<float> WordModel::expect(const std::vector<int> & pieces) const {
    const Impl & m = *impl;
    std::vector<float> out;
    out.reserve(pieces.size());
    for (const int piece : pieces) {
        out.push_back(piece < 0 || piece >= m.vocabSize ? -100.0f : m.next[piece] - m.nextSoftmax.norm);
    }
    return out;
}

std::vector<float> WordModel::score(const std::vector<std::string> & words) {
    Impl & m = *impl;
    const llama_pos start = (llama_pos) m.tokens.size();
    std::vector<float> scores(words.size());
    for (size_t from = 0; from < words.size(); from += CANDIDATES) {
        const size_t to = std::min(words.size(), from + CANDIDATES);
        std::vector<std::vector<llama_token>> tokens;
        std::vector<int> at;
        llama_batch_ext_clear(m.batch);
        for (size_t w = from; w < to; w++) {
            const llama_seq_id seq = (llama_seq_id) (1 + w - from);
            m.fork(seq);
            tokens.push_back(m.tokenize((m.atStart || m.addsSpace ? "" : " ") + words[w], false));
            if (tokens.back().empty()) fail("a candidate is empty");
            at.push_back(-1);
            for (size_t i = 0; i < tokens.back().size(); i++) {
                const int index = m.add(seq, tokens.back()[i], start + (llama_pos) i, true);
                if (i == 0) at.back() = index;
            }
        }
        m.run();
        for (size_t w = from; w < to; w++) {
            const auto & word = tokens[w - from];
            float sum = m.next[word[0]] - m.nextSoftmax.norm;
            for (size_t i = 0; i < word.size(); i++) {
                const float * logits = m.output(at[w - from] + (int) i);
                const Softmax s = softmax(logits, m.endsWord.data(), m.vocabSize);
                sum += i + 1 < word.size() ? logits[word[i + 1]] - s.norm : s.ending;
            }
            scores[w] = sum;
        }
    }
    return scores;
}

WordModel::Choice WordModel::choose(
    const std::vector<std::string> & words, const std::vector<float> & evidence, float weight, int keep) {
    Impl & m = *impl;
    Choice choice;
    choice.scores.assign(words.size(), std::numeric_limits<float>::quiet_NaN());
    std::vector<std::pair<float, int>> hopes; // the most a word can still reach, and which one
    for (size_t w = 0; w < words.size(); w++) {
        const auto tokens = m.tokenize((m.atStart || m.addsSpace ? "" : " ") + words[w], false);
        if (tokens.empty()) fail("a candidate is empty");
        hopes.push_back({ weight * (m.next[tokens[0]] - m.nextSoftmax.norm) + evidence[w], (int) w });
    }
    std::sort(hopes.begin(), hopes.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    if (keep >= 0) {
        std::stable_partition(hopes.begin(), hopes.end(), [&](const auto & h) { return h.second == keep; });
    }
    for (size_t at = 0; at < hopes.size();) {
        // A few at a time: enough to be worth a run of the model, few enough to learn from.
        std::vector<int> round;
        for (; at < hopes.size() && round.size() < 4; at++) {
            if (choice.best >= 0 && hopes[at].first <= choice.score) { at = hopes.size(); break; }
            round.push_back(hopes[at].second);
        }
        if (round.empty()) break;
        std::vector<std::string> texts;
        for (int w : round) texts.push_back(words[w]);
        const auto scores = score(texts);
        choice.evaluated += (int) round.size();
        for (size_t i = 0; i < round.size(); i++) {
            const float total = weight * scores[i] + evidence[round[i]];
            choice.scores[round[i]] = total;
            if (round[i] == keep) choice.keptScore = total;
            if (choice.best < 0 || total > choice.score) { choice.best = round[i]; choice.score = total; }
        }
    }
    return choice;
}

std::vector<std::string> WordModel::predict(int count, int paths, int steps) {
    Impl & m = *impl;
    struct Path { std::string text; float score; llama_token token; bool done; };
    std::vector<int> order(m.vocabSize);
    for (int t = 0; t < m.vocabSize; t++) order[t] = t;
    const int look = std::min(200, m.vocabSize);
    std::partial_sort(order.begin(), order.begin() + look, order.end(), [&](int a, int b) { return m.next[a] > m.next[b]; });

    std::vector<Path> open;
    for (int k = 0; k < look && (int) open.size() < std::min(paths, CANDIDATES); k++) {
        std::string text = m.pieces[order[k]];
        if (!m.atStart) {
            if (text.empty() || text[0] != ' ') continue;
            text.erase(0, 1);
        }
        if (!isWord(text)) continue;
        open.push_back({ text, m.next[order[k]] - m.nextSoftmax.norm, order[k], false });
    }
    for (size_t p = 0; p < open.size(); p++) m.fork((llama_seq_id) (p + 1));

    const llama_pos start = (llama_pos) m.tokens.size();
    for (int step = 0; step < steps; step++) {
        llama_batch_ext_clear(m.batch);
        std::vector<int> at(open.size(), -1);
        bool any = false;
        for (size_t p = 0; p < open.size(); p++) {
            if (open[p].done) continue;
            at[p] = m.add((llama_seq_id) (p + 1), open[p].token, start + step, true);
            any = true;
        }
        if (!any) break;
        m.run();
        for (size_t p = 0; p < open.size(); p++) {
            if (at[p] < 0) continue;
            const float * logits = m.output(at[p]);
            const Softmax s = softmax(logits, m.endsWord.data(), m.vocabSize);
            int best = -1;
            for (int t = 0; t < m.vocabSize; t++) if (m.endsWord[t] == 0.0f && (best < 0 || logits[t] > logits[best])) best = t;
            if (best < 0 || s.ending >= logits[best] - s.norm) {
                open[p].score += s.ending;
                open[p].done = true;
            } else {
                open[p].score += logits[best] - s.norm;
                open[p].text += m.pieces[best];
                open[p].token = best;
            }
        }
    }
    std::map<std::string, float> words;
    for (const Path & p : open) {
        if (!p.done || !isWord(p.text)) continue;
        const auto known = words.find(p.text);
        if (known == words.end() || known->second < p.score) words[p.text] = p.score;
    }
    std::vector<std::pair<float, std::string>> ranked;
    for (const auto & [word, score] : words) ranked.push_back({ -score, word });
    std::sort(ranked.begin(), ranked.end());
    std::vector<std::string> out;
    for (size_t i = 0; i < ranked.size() && (int) i < count; i++) out.push_back(ranked[i].second);
    return out;
}
