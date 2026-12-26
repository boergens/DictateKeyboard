#include "word_model.h"

#include "llama.h"
#include "softmax.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>

namespace {

constexpr int CANDIDATES = 32;           // scored at once, each as a sequence of its own
constexpr llama_seq_id TEXT = 0;         // the text before the cursor; the candidates are 1..CANDIDATES
constexpr llama_seq_id HINT = CANDIDATES + 1;
constexpr llama_seq_id BEFORE = CANDIDATES + 2;   // the hint and what was written before the text
constexpr size_t REMEMBERED = 48;                 // beginnings of words the model has been asked about in one place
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

// The keys a word is typed with: small letters without accents, two for an sharp s, none for an apostrophe. False
// if there is a character in it that is on no letter key, a digit for one.
bool keysOf(const std::string & text, std::string & out) {
    // Latin-1 and Latin Extended-A from U+00C0 on, a letter each; what is no letter or none of ours is a dot.
    static const std::string latin =
        "aaaaaa.ceeeeiiii.nooooo.ouuuuy.saaaaaa.ceeeeiiii.nooooo.ouuuuy.y"
        "aaaaaaccccccccddddeeeeeeeeeegggggggghhhhiiiiiiiiii..jjkk.lllllllllllnnnnnnn..oooooo..rrrrrrssssssssttttttuuuuuuuuuuuuwwyyyzzzzzzs";
    for (size_t i = 0; i < text.size();) {
        const auto c = (unsigned char) text[i];
        if (c < 0x80) {
            if (std::isalpha(c)) out += (char) std::tolower(c); else if (c != '\'') return false;
            i++;
            continue;
        }
        const int length = wordCharacter(text, i);
        if (length <= 0) return false;
        if (length == 2) {
            const int code = (c & 0x1F) << 6 | ((unsigned char) text[i + 1] & 0x3F);
            if (code == 0xDF) out += "ss";
            else if (code - 0xC0 < (int) latin.size() && latin[code - 0xC0] != '.') out += latin[code - 0xC0];
            else return false;
        } else if (c != 0xE2) return false;                       // the typographic apostrophe is typed by nobody
        i += length;
    }
    return true;
}

// The pieces of the vocabulary by the keys they are typed with.
struct Trie {
    struct Node { std::array<int, 26> next; std::vector<llama_token> pieces; Node() { next.fill(-1); } };
    std::vector<Node> nodes { Node() };
    std::vector<int> above { -1 };                          // the node every node hangs on, always an earlier one
    std::vector<int> height { 0 };                          // the most letters that still come below every node
    std::vector<std::pair<llama_token, int>> pieces;        // all of them, with their nodes
    void add(const std::string & keys, llama_token piece) {
        int at = 0, left = (int) keys.size();
        height[at] = std::max(height[at], left);
        for (const char c : keys) {
            const int k = c - 'a';
            if (nodes[at].next[k] < 0) { nodes[at].next[k] = (int) nodes.size(); nodes.emplace_back(); above.push_back(at); height.push_back(0); }
            at = nodes[at].next[k];
            height[at] = std::max(height[at], --left);
        }
        nodes[at].pieces.push_back(piece);
        pieces.push_back({ piece, at });
    }

    // How likely the likeliest piece is at or below every node.
    template <typename Likely> std::vector<float> hopes(const Likely & likely) const {
        std::vector<float> out(nodes.size(), -1e9f);
        for (const auto & [piece, node] : pieces) out[node] = std::max(out[node], likely(piece));
        for (size_t i = nodes.size(); i-- > 1;) out[above[i]] = std::max(out[above[i]], out[i]);
        return out;
    }
};

#ifndef PRESSES_AT_MOST
#define PRESSES_AT_MOST 40
#endif
constexpr int LONGEST = PRESSES_AT_MOST;      // presses in a word

// How well the letters so far explain the first i presses, for every i, and what is needed to go on by a letter.
struct Alignment {
    std::array<float, LONGEST + 1> now, before;      // only as far as there are presses, the rest is never written
    int last = -1, lastButOne = -1;
    int letters = 0;
    float covered = -1e9f;       // how well some beginning of the letters explains all presses,
    int coveredBy = 0;           // and how many letters that is
};
constexpr float NEVER = -1e9f;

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

    std::vector<llama_token> hintTokens, beforeTokens;
    std::vector<llama_token> tokens;     // what sequence TEXT holds
    std::vector<float> next;             // the model's output after it, kept because every call needs it
    Softmax nextSoftmax {};
    std::vector<float> nextHopes;        // Trie::hopes for it, once somebody has asked
    Trie begins, begunAtStart, goesOn;   // pieces that begin a word, behind a space or not, and those that go on with one
    std::vector<llama_token> onward;     // the last kind, and where each of them is in there
    std::vector<int> onwardAt;
    std::vector<llama_token> spaced;     // the pieces that begin a word behind a space, and where each of them is in there
    std::vector<int> spacedAt;

    // What the model said about a beginning of a word, by its pieces: how likely it ends there, and every way to go on.
    struct Known { float ending; std::vector<float> onward, hopes, spaced, spacedHopes; long usedAt = 0; };
    std::map<std::vector<llama_token>, Known> known;
    long clock = 0;                      // counts the questions, to forget first what has not been needed for longest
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
    cp.n_seq_max = CANDIDATES + 3;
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

    for (int t = 0; t < m.vocabSize; t++) {
        const std::string & piece = m.pieces[t];
        const bool isSpaced = !piece.empty() && piece[0] == ' ';
        std::string keys;
        if (piece.size() <= (isSpaced ? 1 : 0) || !keysOf(isSpaced ? piece.substr(1) : piece, keys)) continue;
        if (isSpaced) {
            if (keys.empty()) continue;
            m.begins.add(keys, t);
            m.spacedAt.resize(t + 1, -1);
            m.spacedAt[t] = (int) m.spaced.size();
            m.spaced.push_back(t);
        }
        else {
            m.goesOn.add(keys, t);
            m.onwardAt.resize(t + 1, -1);
            m.onwardAt[t] = (int) m.onward.size();
            m.onward.push_back(t);
            if (!keys.empty()) m.begunAtStart.add(keys, t);
        }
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

void WordModel::setContext(const std::string & before, const std::string & text) {
    Impl & m = *impl;
    const std::string whole = m.hint + before + text;
    auto tokens = m.tokenize(whole, true);
    if (tokens.empty()) tokens = m.tokenize("\n", false);
    if (tokens == m.tokens) return;

    const auto startsWith = [](const std::vector<llama_token> & all, const std::vector<llama_token> & head) {
        return !head.empty() && head.size() < all.size() && std::equal(head.begin(), head.end(), all.begin());
    };
    m.known.clear();
    size_t from = 0;
    if (startsWith(tokens, m.tokens)) {
        from = m.tokens.size();
    } else {
        // Not every model can take back a part of what it read, so go back to a place that was kept.
        if (!before.empty()) {
            const auto wanted = m.tokenize(m.hint + before, true);
            if (wanted != m.beforeTokens && startsWith(tokens, wanted)) {
                llama_memory_seq_rm(m.memory, BEFORE, -1, -1);
                size_t at = 0;
                if (startsWith(wanted, m.hintTokens)) { llama_memory_seq_cp(m.memory, HINT, BEFORE, -1, -1); at = m.hintTokens.size(); }
                m.beforeTokens.clear();
                m.append(BEFORE, wanted, at);
                m.beforeTokens = wanted;
            }
        }
        llama_memory_seq_rm(m.memory, TEXT, -1, -1);
        if (startsWith(tokens, m.beforeTokens)) {
            llama_memory_seq_cp(m.memory, BEFORE, TEXT, -1, -1);
            from = m.beforeTokens.size();
        } else if (startsWith(tokens, m.hintTokens)) {
            llama_memory_seq_cp(m.memory, HINT, TEXT, -1, -1);
            from = m.hintTokens.size();
        }
    }
    m.tokens.clear();                    // should the model fail now, nothing half-read is trusted
    const float * logits = m.append(TEXT, tokens, from);
    m.next.assign(logits, logits + m.vocabSize);
    m.nextSoftmax = softmax(m.next.data(), m.endsWord.data(), m.vocabSize);
    m.tokens = std::move(tokens);
    m.nextHopes.clear();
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

std::vector<WordModel::Decoded> WordModel::decode(const Presses & presses, int count, int beam, int * runs, bool isOver) {
    Impl & m = *impl;
    const int n = (int) presses.letters.size();
    if (runs) *runs = 0;
    if (n == 0 || n > LONGEST) return {};
    const auto isAgain = [&](int i) { return i < (int) presses.isAgain.size() && presses.isAgain[i]; };
    const auto extra = [&](std::array<float, LONGEST + 1> & row) {
        for (int i = 1; i <= n; i++) row[i] = std::max(row[i], row[i - 1] + (isAgain(i - 1) ? presses.doubled : presses.extra));
    };
    const auto step = [&](const Alignment & a, int letter) {
        Alignment b;
        const float missed = letter == a.last ? presses.missedDouble : presses.missed;
        for (int i = 0; i <= n; i++) {
            b.now[i] = a.now[i] + missed;
            if (i > 0) b.now[i] = std::max(b.now[i], a.now[i - 1] + presses.letters[i - 1][letter]);
            if (i > 1 && a.letters > 0 && letter != a.last) {
                b.now[i] = std::max(b.now[i], a.before[i - 2] + presses.letters[i - 1][a.last] + presses.letters[i - 2][letter] + presses.swapped);
            }
        }
        extra(b.now);
        b.before = a.now;
        b.last = letter;
        b.letters = a.letters + 1;
        b.covered = a.covered;
        b.coveredBy = a.coveredBy;
        if (b.now[n] > b.covered) { b.covered = b.now[n]; b.coveredBy = b.letters; }
        return b;
    };
    // What the presses that are still to be explained will cost at the least, as experience has it: without it, whoever
    // has explained few of them would look best.
    constexpr float AHEAD = -1.3f, BEHIND = 6;
    const auto hope = [&](const Alignment & a) {
        float best = NEVER;
        for (int i = 0; i <= n; i++) best = std::max(best, a.now[i] + AHEAD * (n - i));
        return isOver ? best : std::max(best, a.covered);
    };

    // [hope] is what experience expects and no bound: letters that fit cost nothing, and it rises by what was expected.
    const auto slack = [&](const Alignment & a) {
        int behind = 0;
        float best = NEVER;
        for (int i = 0; i <= n; i++) if (a.now[i] + AHEAD * (n - i) > best) { best = a.now[i] + AHEAD * (n - i); behind = n - i; }
        return -AHEAD * std::min(behind, 6);
    };

    // How well any word that goes on from here by at most [more] letters can explain all presses at the most. The presses
    // there are no letters for are stray ones.
    std::array<int, LONGEST + 1> againFrom {};
    for (int i = n; i-- > 0;) againFrom[i] = againFrom[i + 1] + (isAgain(i) ? 1 : 0);
    const auto reach = [&](const Alignment & a, int more) {
        float best = isOver ? NEVER : a.covered;
        for (int i = 0; i <= n; i++) {
            const int stray = std::max(0, n - i - more), again = std::min(stray, againFrom[i]);
            best = std::max(best, a.now[i] + again * presses.doubled + (stray - again) * presses.extra);
        }
        return best;
    };

    struct Path {
        std::vector<llama_token> tokens; std::string text; float model; Alignment at; float promise; float capitals;
        float word = NEVER;      // what it comes to as a word that explains all presses, but for how likely it is to end there
    };
    const auto capitals = [&](const std::string & text, bool isBeginning) {
        float cost = 0;
        const size_t first = text[0] == ' ' ? 1 : 0;
        for (size_t i = 0; i < text.size(); i++) {
            const auto c = (unsigned char) text[i];
            if (c == '\'' || (c == 0xE2 && i + 2 < text.size() && (unsigned char) text[i + 2] == 0x99)) cost += presses.mark;
            const bool isCapital = (c >= 'A' && c <= 'Z') || (c == 0xC3 && i + 1 < text.size() && (unsigned char) text[i + 1] < 0x9F);
            if (isCapital) cost += (isBeginning || first == 1) && i == first ? presses.capital : presses.innerCapital;
        }
        return cost;
    };
    std::vector<Path> open;
    std::map<std::string, Decoded> done;
    float best = NEVER;
    int ran = 0;
    using Bests = std::priority_queue<float, std::vector<float>, std::greater<float>>;
    Bests words;         // what the [count] best words that explain all presses come to
    const auto isAnother = [&](float word) { words.push(word); if ((int) words.size() > count) words.pop(); };

    const llama_pos start = (llama_pos) m.tokens.size();
    const auto keep = [&](const Path & p, float fingers, float model) {
        fingers += p.capitals;
        const float total = fingers + presses.trust * model;
        if (fingers < NEVER / 2) return;
        best = std::max(best, total);
        auto & known = done[p.text];
        if (!known.text.empty() && known.total >= total) return;
        known = { p.text, total, fingers, model, {}, p.text };
        for (const llama_token t : p.tokens) known.pieces.push_back(m.pieces[t]);
        if (isOver) return;
        isAnother(total);
        // Where the letters end that the presses account for.
        size_t end = 0;
        std::string keys;
        while (end < p.text.size() && (int) keys.size() < p.at.coveredBy) {
            const int length = std::max(1, wordCharacter(p.text, end));
            keysOf(p.text.substr(end, length), keys);
            end += length;
        }
        known.begun = p.text.substr(0, end);
    };

    // All the ways to go on from [from] with one more piece, given how likely the model holds each to be there.
    // [hopes] says so for the best piece below every node, so that whole branches can be left out: only what may still
    // be among the [beam] best is looked at.
    const auto extend = [&](const Path & from, const Trie & trie, const auto & likely, const std::vector<float> & hopes, std::vector<Path> & out, Bests & bests) {
        // Not worth following either: what is so far behind the best word there is that it will not catch up.
        const auto bar = [&] { return std::max((int) bests.size() < beam ? NEVER : bests.top(), best - BEHIND); };
        // A word that explains all presses does not have to be among the [beam] best, where it would lose to beginnings of
        // which everything is still hoped for. While the word is being typed it is an answer as it is, and needs no run of
        // the model. When it is over that is still to tell how likely it ends there, which makes nothing better.
        const auto wordBar = [&] { return std::max((int) words.size() < count ? NEVER : words.top(), isOver ? best : best - BEHIND); };
        const float so = presses.trust * from.model + from.capitals;
        const auto walk = [&](const auto & self, int node, const Alignment & a) -> void {
            for (const llama_token t : trie.nodes[node].pieces) {
                const float likelihood = likely(t);
                float promise = so + presses.trust * likelihood + hope(a);
                float word = so + presses.trust * likelihood + (isOver ? a.now[n] : a.covered);
                if (promise <= bar() && word <= wordBar()) continue;
                const std::string piece = from.tokens.empty() && m.pieces[t][0] == ' ' ? m.pieces[t].substr(1) : m.pieces[t];
                const float cost = capitals(piece, from.tokens.empty());
                promise += cost;
                word += cost;
                const bool isFollowed = promise > bar(), isWord = word > wordBar();
                if (!isFollowed && !isWord) continue;
                Path p { from.tokens, from.text + piece, from.model + likelihood, a, promise, from.capitals + cost, word };
                p.tokens.push_back(t);
                if (!isOver) keep(p, p.at.covered, p.model);
                else if (isWord) isAnother(word);
                if (!isFollowed && !isOver) continue;
                if (isFollowed) {
                    bests.push(promise);
                    if ((int) bests.size() > beam) bests.pop();
                }
                out.push_back(std::move(p));
            }
            std::array<std::pair<float, int>, 26> ways;
            int count = 0;
            for (int k = 0; k < 26; k++) {
                const int next = trie.nodes[node].next[k];
                // Before the letter is held against the presses: no letter makes the piece likelier.
                if (next >= 0 && so + presses.trust * hopes[next] > std::min(bar(), wordBar())) ways[count++] = { hopes[next], k };
            }
            std::sort(ways.begin(), ways.begin() + count, [](const auto & x, const auto & y) { return x.first > y.first; });
            for (int w = 0; w < count; w++) {
                const int k = ways[w].second, next = trie.nodes[node].next[k];
                const Alignment b = step(a, k);
                const float likeliest = so + presses.trust * hopes[next];
                if (likeliest + hope(b) + slack(b) > bar() || likeliest + reach(b, trie.height[next]) > wordBar()) self(self, next, b);
            }
        };
        walk(walk, 0, from.at);
    };
    // The [beam] most promising, and when the word is over those that would do as they are as well.
    const auto keepBest = [&](std::vector<Path> & paths) {
        std::sort(paths.begin(), paths.end(), [](const Path & a, const Path & b) { return a.promise > b.promise; });
        if ((int) paths.size() <= beam) return;
        const auto rest = paths.begin() + beam;
        auto end = rest;
        if (isOver) {
            std::sort(rest, paths.end(), [](const Path & a, const Path & b) { return a.word > b.word; });
            while (end != paths.end() && end - rest < count && end->word > std::max(best, NEVER / 2)) ++end;
        }
        paths.erase(end, paths.end());
    };

    Path root { {}, "", 0, {}, 0, 0 };
    root.at.now.fill(NEVER);
    root.at.before.fill(NEVER);
    root.at.now[0] = 0;
    extra(root.at.now);
    {
        const Trie & trie = m.atStart ? m.begunAtStart : m.begins;
        const auto likely = [&](llama_token t) { return m.next[t] - m.nextSoftmax.norm; };
        if (m.nextHopes.empty()) m.nextHopes = trie.hopes(likely);
        Bests bests;
        extend(root, trie, likely, m.nextHopes, open, bests);
    }
    keepBest(open);
    // What the word is as it was typed is asked in any case, with a capital and without, in the pieces it is usually written
    // in: whatever else looks promising, what comes out is not to be worse than that.
    std::vector<Path> asTyped;
    if (isOver) for (const bool isCapital : { false, true }) {
        std::string text;
        for (int i = 0; i < n; i++) {
            const auto & letters = presses.letters[i];
            const bool isSpace = !presses.spaces.empty() && presses.spaces[i] == 0;
            if (isSpace && (text.empty() || text.back() == ' ')) continue;
            text += isSpace ? ' ' : (char) ('a' + (std::max_element(letters.begin(), letters.end()) - letters.begin()));
        }
        if (isCapital) text[0] = (char) (text[0] - 'a' + 'A');
        asTyped.push_back({ m.tokenize((m.atStart || m.addsSpace ? "" : " ") + text, false), text, 0, {}, 0, capitals(text, true) });
    }
    // While the word is being typed the model is run once at the most. It goes on from what it has said about shorter
    // beginnings at earlier presses, and so gets one piece further with every press, which is as fast as pieces come.
    for (int round = 0; round < std::max(8, presses.spaces.empty() ? 0 : n) && !open.empty(); round++) {
        if (!isOver && ran > 0) {
            open.erase(std::remove_if(open.begin(), open.end(), [&](const Path & p) { return !m.known.count(p.tokens); }), open.end());
        }
        // What has been found out while the word was typed is often enough: then nothing that is still to be asked about can
        // come near the best word, and the model does not have to be run.
        if (isOver) {
            for (const Path & p : open) {
                const auto known = m.known.find(p.tokens);
                if (known != m.known.end()) keep(p, p.at.now[n], p.model + known->second.ending);
            }
            open.erase(std::remove_if(open.begin(), open.end(), [&](const Path & p) {
                return !m.known.count(p.tokens) && presses.trust * p.model + p.capitals + *std::max_element(p.at.now.begin(), p.at.now.begin() + n + 1) <= best - BEHIND;
            }), open.end());
        }
        // Each with whether something has to be known about all its beginnings as well.
        std::vector<std::pair<const Path *, bool>> unknown;
        for (const Path & p : open) {
            const auto known = m.known.find(p.tokens);
            if (known == m.known.end()) unknown.push_back({ &p, false }); else known->second.usedAt = m.clock;
        }
        if (round == 0) {
            const auto isKnown = [&](const Path & p) {
                for (size_t i = 1; i <= p.tokens.size(); i++) if (!m.known.count({ p.tokens.begin(), p.tokens.begin() + i })) return false;
                return true;
            };
            // The one with a capital only if the model has to be run anyway.
            bool isAskedAsTyped = false;
            for (size_t i = asTyped.size(); i-- > 0;) {
                if (isKnown(asTyped[i])) continue;
                const float atBest = presses.trust * (m.next[asTyped[i].tokens[0]] - m.nextSoftmax.norm) + asTyped[i].capitals;
                if (atBest <= best - BEHIND || (i > 0 && unknown.empty() && isKnown(asTyped[0]))) asTyped.erase(asTyped.begin() + i);
                else isAskedAsTyped = true;
            }
            if (isAskedAsTyped) for (const Path & p : asTyped) if (!isKnown(p)) unknown.push_back({ &p, true });
        }
        for (size_t first = 0, last; first < unknown.size(); first = last) {
            size_t size = 0;
            for (last = first; last < unknown.size() && last < first + CANDIDATES; last++) {
                size += unknown[last].first->tokens.size();
                if (last > first && size > BATCH) break;
            }
            llama_batch_ext_clear(m.batch);
            std::vector<std::pair<std::vector<llama_token>, int>> asked;
            for (size_t p = first; p < last; p++) {
                const auto & tokens = unknown[p].first->tokens;
                const llama_seq_id seq = (llama_seq_id) (1 + p - first);
                m.fork(seq);
                for (size_t i = 0; i < tokens.size(); i++) {
                    const bool isAsked = i + 1 == tokens.size() || unknown[p].second;
                    const int index = m.add(seq, tokens[i], start + (llama_pos) i, isAsked);
                    if (isAsked) asked.push_back({ { tokens.begin(), tokens.begin() + i + 1 }, index });
                }
            }
            m.run();
            ran++;
            for (const auto & [tokens, index] : asked) {
                auto & known = m.known[tokens];
                known.usedAt = m.clock;
                if (!known.onward.empty()) continue;
                const float * logits = m.output(index);
                const Softmax s = softmax(logits, m.endsWord.data(), m.vocabSize);
                known.ending = s.ending;
                known.onward.resize(m.onward.size());
                for (size_t i = 0; i < m.onward.size(); i++) known.onward[i] = logits[m.onward[i]] - s.norm;
                known.hopes = m.goesOn.hopes([&](llama_token t) { return known.onward[m.onwardAt[t]]; });
                if (presses.spaces.empty()) continue;
                known.spaced.resize(m.spaced.size());
                for (size_t i = 0; i < m.spaced.size(); i++) known.spaced[i] = logits[m.spaced[i]] - s.norm;
            }
        }
        if (round == 0) for (Path & p : asTyped) {
            p.model = m.next[p.tokens[0]] - m.nextSoftmax.norm;
            std::vector<llama_token> before { p.tokens[0] };
            for (size_t i = 1; i < p.tokens.size(); i++) {
                const auto & known = m.known.at(before);
                const int at = p.tokens[i] < (int) m.onwardAt.size() ? m.onwardAt[p.tokens[i]] : -1;
                const int spacedAt = p.tokens[i] < (int) m.spacedAt.size() ? m.spacedAt[p.tokens[i]] : -1;
                p.model += at >= 0 ? known.onward[at] : spacedAt >= 0 ? known.spaced[spacedAt] : NEVER;
                before.push_back(p.tokens[i]);
            }
            keep(p, 0, p.model + m.known.at(before).ending);
        }
        std::vector<Path> next;
        Bests bests;
        words = {};
        if (!isOver) for (const auto & [text, word] : done) isAnother(word.total);
        for (const Path & p : open) {
            auto & known = m.known.at(p.tokens);
            if (isOver) keep(p, p.at.now[n], p.model + known.ending);
            extend(p, m.goesOn, [&](llama_token t) { return known.onward[m.onwardAt[t]]; }, known.hopes, next, bests);
            // The word ends here, and one of the presses that are left was the space behind it.
            if (!isOver || presses.spaces.empty()) continue;
            Path behind = p;
            behind.at.before.fill(NEVER);
            behind.at.last = -1;
            bool isPossible = false;
            for (int i = n; i >= 0; i--) {
                const bool isSpace = i > 0 && i < n && presses.spaces[i - 1] > NEVER / 2 && p.at.now[i - 1] > NEVER / 2;
                behind.at.now[i] = isSpace ? p.at.now[i - 1] + presses.spaces[i - 1] + (presses.spaces[i - 1] < 0 ? presses.split : 0) : NEVER;
                if (i < n) behind.at.now[i] = std::max(behind.at.now[i], p.at.now[i] + presses.noSpace);
                isPossible = isPossible || behind.at.now[i] > NEVER / 2;
            }
            if (!isPossible) continue;
            extra(behind.at.now);
            const auto likely = [&](llama_token t) { return known.spaced[m.spacedAt[t]]; };
            if (known.spacedHopes.empty()) known.spacedHopes = m.begins.hopes(likely);
            extend(behind, m.begins, likely, known.spacedHopes, next, bests);
        }
        // A word only gets less likely the longer it is.
        if (isOver) next.erase(std::remove_if(next.begin(), next.end(), [&](const Path & p) {
            return presses.trust * p.model + p.capitals + *std::max_element(p.at.now.begin(), p.at.now.begin() + n + 1) <= best;
        }), next.end());
        keepBest(next);
        open = std::move(next);
    }
    if (runs) *runs = ran;
    m.clock++;
    while (m.known.size() > REMEMBERED) {
        m.known.erase(std::min_element(m.known.begin(), m.known.end(), [](const auto & a, const auto & b) { return a.second.usedAt < b.second.usedAt; }));
    }
    std::vector<Decoded> out;
    for (auto & [text, word] : done) out.push_back(std::move(word));
    std::sort(out.begin(), out.end(), [](const Decoded & a, const Decoded & b) { return a.total > b.total; });
    if ((int) out.size() > count) out.resize(count);
    return out;
}

std::vector<WordModel::Decoded> WordModel::read(const Presses & presses, int count, int beam, int * runs) {
    Impl & m = *impl;
    const int n = (int) presses.letters.size();
    if (runs) *runs = 0;
    if (n == 0 || n > LONGEST) return {};
    constexpr float AHEAD = -1.3f, WIDTH = 14;
    const auto isAgain = [&](int i) { return i < (int) presses.isAgain.size() && presses.isAgain[i]; };
    const auto extra = [&](std::array<float, LONGEST + 1> & row) {
        for (int i = 1; i <= n; i++) row[i] = std::max(row[i], row[i - 1] + (isAgain(i - 1) ? presses.doubled : presses.extra));
    };
    const auto step = [&](const Alignment & a, int letter) {
        Alignment b;
        const float missed = letter == a.last ? presses.missedDouble : presses.missed;
        for (int i = 0; i <= n; i++) {
            b.now[i] = a.now[i] + missed;
            if (i > 0) b.now[i] = std::max(b.now[i], a.now[i - 1] + presses.letters[i - 1][letter]);
            if (i > 1 && a.last >= 0 && letter != a.last) {
                b.now[i] = std::max(b.now[i], a.before[i - 2] + presses.letters[i - 1][a.last] + presses.letters[i - 2][letter] + presses.swapped);
            }
        }
        extra(b.now);
        b.before = a.now;
        b.last = letter;
        b.letters = a.letters + 1;
        return b;
    };
    const auto space = [&](const Alignment & a) {
        Alignment b;
        for (int i = 0; i <= n; i++) {
            b.now[i] = a.now[i] + presses.noSpace;
            if (i > 0 && !presses.spaces.empty()) b.now[i] = std::max(b.now[i], a.now[i - 1] + presses.spaces[i - 1] + (presses.spaces[i - 1] < 0 ? presses.split : 0));
        }
        extra(b.now);
        b.before.fill(NEVER);
        b.letters = a.letters;
        return b;
    };
    // How far a reading has come, and what it promises.
    const auto place = [&](const Alignment & a) {
        int at = 0;
        float best = NEVER;
        for (int i = 0; i <= n; i++) { const float s = a.now[i] + AHEAD * (n - i); if (s >= best) { best = s; at = i; } }
        return std::pair { at, best };
    };
    struct Reading { std::vector<llama_token> tokens; std::string text; float model, capitals; Alignment at; float promise; };
    const auto capitals = [&](const std::string & text, bool isBeginning) {
        float cost = 0;
        const size_t first = text[0] == ' ' ? 1 : 0;
        for (size_t i = 0; i < text.size(); i++) {
            const auto c = (unsigned char) text[i];
            const bool isCapital = (c >= 'A' && c <= 'Z') || (c == 0xC3 && i + 1 < text.size() && (unsigned char) text[i + 1] < 0x9F);
            if (isCapital) cost += (isBeginning || first == 1) && i == first ? presses.capital : presses.innerCapital;
        }
        return cost;
    };
    std::vector<std::map<std::string, Reading>> reached(n + 1);   // by how many presses they explain, one for each text
    float bestPromise = NEVER;
    const auto worst = [&](std::map<std::string, Reading> & there) {
        return std::min_element(there.begin(), there.end(), [](const auto & a, const auto & b) { return a.second.promise < b.second.promise; });
    };
    const auto extend = [&](const Reading & from, int done, const Alignment & start, const Trie & trie, const auto & likely, const std::vector<float> & hopes) {
        const float so = presses.trust * from.model + from.capitals;
        const auto walk = [&](const auto & self, int node, const Alignment & a) -> void {
            if (!trie.nodes[node].pieces.empty()) {
                const auto [at, hope] = place(a);
                auto & there = reached[std::min(n, std::max(at, done + 1))];
                for (const llama_token t : trie.nodes[node].pieces) {
                    const float likelihood = likely(t);
                    float promise = so + presses.trust * likelihood + hope;
                    if (promise < bestPromise - WIDTH || ((int) there.size() >= beam && promise <= worst(there)->second.promise)) continue;
                    const std::string piece = from.tokens.empty() && m.pieces[t][0] == ' ' ? m.pieces[t].substr(1) : m.pieces[t];
                    const float cost = capitals(piece, from.tokens.empty());
                    promise += cost;
                    Reading r { from.tokens, from.text + piece, from.model + likelihood, from.capitals + cost, a, promise };
                    r.tokens.push_back(t);
                    const auto same = there.find(r.text);
                    if (same != there.end()) { if (same->second.promise < promise) same->second = std::move(r); continue; }
                    if ((int) there.size() >= beam) {
                        const auto last = worst(there);
                        if (last->second.promise >= promise) continue;
                        there.erase(last);
                    }
                    bestPromise = std::max(bestPromise, promise);
                    there.emplace(r.text, std::move(r));
                }
            }
            for (int k = 0; k < 26; k++) {
                const int next = trie.nodes[node].next[k];
                if (next < 0) continue;
                const float likeliest = so + presses.trust * hopes[next];
                if (likeliest < bestPromise - WIDTH) continue;
                const Alignment b = step(a, k);
                const auto [at, hope] = place(b);
                if (likeliest + hope - AHEAD * std::min(n - at, 6) >= bestPromise - WIDTH) self(self, next, b);
            }
        };
        walk(walk, 0, start);
    };
    Reading root { {}, "", 0, 0, {}, 0 };
    root.at.now.fill(NEVER);
    root.at.before.fill(NEVER);
    root.at.now[0] = 0;
    extra(root.at.now);
    {
        const Trie & trie = m.atStart ? m.begunAtStart : m.begins;
        const auto likely = [&](llama_token t) { return m.next[t] - m.nextSoftmax.norm; };
        if (m.nextHopes.empty()) m.nextHopes = trie.hopes(likely);
        extend(root, 0, root.at, trie, likely, m.nextHopes);
    }
    const llama_pos start = (llama_pos) m.tokens.size();
    int ran = 0;
    std::map<std::string, Decoded> done;
    for (int i = 1; i <= n; i++) {
        // Against what is still in the race: a rare name costs all of them more than was hoped for.
        bestPromise = NEVER;
        for (int j = i; j <= n; j++) for (const auto & [text, r] : reached[j]) bestPromise = std::max(bestPromise, r.promise);
        std::vector<const Reading *> unknown;
        for (const auto & [text, r] : reached[i]) if (r.promise >= bestPromise - WIDTH && !m.known.count(r.tokens)) unknown.push_back(&r);
        for (size_t first = 0, last; first < unknown.size(); first = last) {
            size_t size = 0;
            for (last = first; last < unknown.size() && last < first + CANDIDATES; last++) {
                size += unknown[last]->tokens.size();
                if (last > first && size > BATCH) break;
            }
            llama_batch_ext_clear(m.batch);
            std::vector<int> at;
            for (size_t p = first; p < last; p++) {
                const auto & tokens = unknown[p]->tokens;
                const llama_seq_id seq = (llama_seq_id) (1 + p - first);
                m.fork(seq);
                int index = 0;
                for (size_t k = 0; k < tokens.size(); k++) index = m.add(seq, tokens[k], start + (llama_pos) k, k + 1 == tokens.size());
                at.push_back(index);
            }
            m.run();
            ran++;
            for (size_t p = first; p < last; p++) {
                const float * logits = m.output(at[p - first]);
                const Softmax s = softmax(logits, m.endsWord.data(), m.vocabSize);
                auto & known = m.known[unknown[p]->tokens];
                known.ending = s.ending;
                known.onward.resize(m.onward.size());
                for (size_t k = 0; k < m.onward.size(); k++) known.onward[k] = logits[m.onward[k]] - s.norm;
                known.spaced.resize(m.spaced.size());
                for (size_t k = 0; k < m.spaced.size(); k++) known.spaced[k] = logits[m.spaced[k]] - s.norm;
            }
        }
        for (const auto & [text, r] : reached[i]) {
            if (r.promise < bestPromise - WIDTH) continue;
            auto & known = m.known.at(r.tokens);
            if (r.at.now[n] > NEVER / 2) {
                const float fingers = r.at.now[n] + r.capitals, model = r.model + known.ending, total = fingers + presses.trust * model;
                auto & word = done[text];
                if (word.text.empty() || word.total < total) {
                    word = { text, total, fingers, model, {}, text };
                    for (const llama_token t : r.tokens) word.pieces.push_back(m.pieces[t]);
                }
            }
            if (i == n) continue;
            const auto onward = [&](llama_token t) { return known.onward[m.onwardAt[t]]; };
            if (known.hopes.empty()) known.hopes = m.goesOn.hopes(onward);
            extend(r, i, r.at, m.goesOn, onward, known.hopes);
            const auto spaced = [&](llama_token t) { return known.spaced[m.spacedAt[t]]; };
            if (known.spacedHopes.empty()) known.spacedHopes = m.begins.hopes(spaced);
            extend(r, i, space(r.at), m.begins, spaced, known.spacedHopes);
            known = {};                  // it takes megabytes, and nobody comes back to it here
            m.known.erase(r.tokens);
        }
        reached[i].clear();
    }
    m.known.clear();
    if (runs) *runs = ran;
    std::vector<Decoded> out;
    for (auto & [text, word] : done) out.push_back(std::move(word));
    std::sort(out.begin(), out.end(), [](const Decoded & a, const Decoded & b) { return a.total > b.total; });
    if ((int) out.size() > count) out.resize(count);
    return out;
}
