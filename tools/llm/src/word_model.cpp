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

// For streams: no piece has more letters than REACH, so that what lies further back does not change with a new press; no
// more than AROUND presses are stray or missing in what is open; and what the readings of the last SHARED_AFTER presses have
// in common stays, even if a few of these are taken back.
constexpr int REACH = 16, AROUND = 7, SHARED_AFTER = 20;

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

bool startsWith(const std::string & text, const std::string & head) { return text.compare(0, head.size(), head) == 0; }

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

// A stream of presses that is being read, see WordModel::read.
struct Stream {
    // How likely the model holds everything that may follow a reading, in tenths of a nat below zero: there are many of
    // them, and each would take megabytes otherwise. In the order in which the pieces are in the tries.
    struct Next { float ending; std::vector<uint8_t> onward, onwardHopes, spaced, spacedHopes; };
    struct Reading {
        std::vector<llama_token> tokens;
        std::vector<float> likely;       // each of them
        std::vector<float> marks;        // and what its capitals cost
        std::string text;
        float model = 0, capitals = 0;
        Alignment at;
        float score = 0;                 // with the presses it explains
    };
    bool isOpen = false;
    std::string before, context;
    int gone = 0;
    WordModel::Presses presses;
    std::vector<std::vector<Reading>> reached;   // by how many presses they explain
    std::map<std::vector<llama_token>, Next> next;
    std::vector<llama_token> shared;     // what all readings begin with: sequence TEXT holds it behind the context
    bool isRootKnown = false;            // whether the model's output after the context is at hand
    bool isCatchingUp = false;
    int beam = 6;
};

struct WordModel::Impl {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t memory = nullptr;
    int vocabSize = 0;
    int most = 0;                        // tokens of a text, so that there is room left for what is read behind it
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
    Stream stream;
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

    std::vector<uint8_t> tenths(const float * logits, float norm, const std::vector<llama_token> & which) const {
        std::vector<uint8_t> out(which.size());
        for (size_t i = 0; i < which.size(); i++) out[i] = (uint8_t) std::min(255.0f, std::max(0.0f, (norm - logits[which[i]]) * 10 + 0.5f));
        return out;
    }

    static std::vector<uint8_t> hopesOf(const Trie & trie, const std::vector<uint8_t> & likely) {
        std::vector<uint8_t> out(trie.nodes.size(), 255);
        for (size_t i = 0; i < likely.size(); i++) { auto & at = out[trie.pieces[i].second]; at = std::min(at, likely[i]); }
        for (size_t i = out.size(); i-- > 1;) out[trie.above[i]] = std::min(out[trie.above[i]], out[i]);
        return out;
    }

    // Ends the stream: sequence TEXT holds the context and nothing else again, or nothing at all.
    void closeStream() {
        if (!stream.shared.empty()) {
            // Not every model can take back a part of what it has read.
            if (!llama_memory_seq_rm(memory, TEXT, (llama_pos) tokens.size(), -1)) { llama_memory_seq_rm(memory, TEXT, -1, -1); tokens.clear(); }
        }
        // What the model says after the context is only known if it was read to its end.
        if (!stream.isRootKnown && !tokens.empty()) {
            if (llama_memory_seq_rm(memory, TEXT, (llama_pos) tokens.size() - 1, -1)) tokens.pop_back(); else tokens.clear();
        }
        known.clear();
        stream = Stream();
    }

    bool runFor(const std::vector<const Stream::Reading *> & readings);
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
    m.most = params.contextTokens * 7 / 8;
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
    if (m.stream.isOpen) m.closeStream();
    std::string earlier = before, whole = m.hint + earlier + text;
    auto tokens = m.tokenize(whole, true);
    // More than there is room for, in a script of which every character takes a token for one: the oldest lines go.
    while ((int) tokens.size() > m.most && !earlier.empty()) {
        const size_t cut = earlier.find('\n', earlier.size() / 4);
        earlier = cut == std::string::npos ? "" : earlier.substr(cut + 1);
        whole = m.hint + earlier + text;
        tokens = m.tokenize(whole, true);
    }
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
        // Make room first: the old text and the new one together may be more than there is. The candidates hold on to it, too.
        for (llama_seq_id seq = TEXT; seq <= CANDIDATES; seq++) llama_memory_seq_rm(m.memory, seq, -1, -1);
        // Not every model can take back a part of what it read, so go back to a place that was kept.
        if (!earlier.empty()) {
            auto wanted = m.tokenize(m.hint + earlier, true);
            // Without the last one, a line break: where no text stands yet, something has to be left to read.
            if (wanted.size() > 1) wanted.pop_back();
            if (wanted != m.beforeTokens && startsWith(tokens, wanted)) {
                size_t at = 0;
                if (startsWith(wanted, m.beforeTokens)) {
                    at = m.beforeTokens.size();          // a message more, and all the others are still there
                } else {
                    llama_memory_seq_rm(m.memory, BEFORE, -1, -1);
                    if (startsWith(wanted, m.hintTokens)) { llama_memory_seq_cp(m.memory, HINT, BEFORE, -1, -1); at = m.hintTokens.size(); }
                }
                m.beforeTokens.clear();
                m.append(BEFORE, wanted, at);
                m.beforeTokens = wanted;
            }
        }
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

int WordModel::pressesAtMost() { return LONGEST; }

// Asks the model what may follow [readings], as far as that is not known. True if it had to be run.
bool WordModel::Impl::runFor(const std::vector<const Stream::Reading *> & readings) {
    std::vector<const Stream::Reading *> unknown;
    for (const auto * r : readings) if (!stream.next.count(r->tokens)) unknown.push_back(r);
    if (unknown.empty()) return false;
    const llama_pos start = (llama_pos) tokens.size();
    const size_t shared = stream.shared.size();
    for (size_t first = 0, last; first < unknown.size(); first = last) {
        size_t size = 0;
        for (last = first; last < unknown.size() && last < first + CANDIDATES; last++) {
            size += unknown[last]->tokens.size() - shared;
            if (last > first && size > BATCH) break;
        }
        llama_batch_ext_clear(batch);
        std::vector<int> at;
        for (size_t p = first; p < last; p++) {
            const auto & path = unknown[p]->tokens;
            const llama_seq_id seq = (llama_seq_id) (1 + p - first);
            fork(seq);
            int index = 0;
            for (size_t k = shared; k < path.size(); k++) index = add(seq, path[k], start + (llama_pos) k, k + 1 == path.size());
            at.push_back(index);
        }
        run();
        for (size_t p = first; p < last; p++) {
            const float * logits = output(at[p - first]);
            const Softmax s = softmax(logits, endsWord.data(), vocabSize);
            auto & next = stream.next[unknown[p]->tokens];
            next.ending = s.ending;
            next.onward = tenths(logits, s.norm, onward);
            next.onwardHopes = hopesOf(goesOn, next.onward);
            next.spaced = tenths(logits, s.norm, spaced);
            next.spacedHopes = hopesOf(begins, next.spaced);
        }
        // What all readings have in common does not have to be read again for each of them. The last piece has to stay, as
        // its output is wanted.
        if (last < unknown.size()) continue;
        std::vector<llama_token> common = unknown[first]->tokens;
        common.pop_back();
        const int n = (int) stream.reached.size() - 1;
        for (int i = std::max(1, n - SHARED_AFTER); i <= n; i++) for (const auto & r : stream.reached[i]) {
            size_t k = 0;
            while (k < common.size() && k + 1 < r.tokens.size() && common[k] == r.tokens[k]) k++;
            common.resize(k);
        }
        if (common.size() > shared) {
            llama_memory_seq_cp(memory, 1, TEXT, start + (llama_pos) shared, start + (llama_pos) common.size());
            stream.shared = common;
        }
    }
    return true;
}

bool WordModel::readAhead() {
    Impl & m = *impl;
    if (!m.stream.isOpen || m.stream.reached.size() < 2) return false;
    std::vector<const Stream::Reading *> last;
    for (const auto & r : m.stream.reached.back()) last.push_back(&r);
    return !last.empty() && m.runFor(last);
}

std::vector<WordModel::Decoded> WordModel::read(const std::string & before, const std::string & context, int gone, const Presses & presses, int count, int beam, int * runs, bool isOver) {
    Impl & m = *impl;
    Stream & s = m.stream;
    const int n = (int) presses.letters.size();
    if (runs) *runs = 0;
    if (n == 0 || n > LONGEST) return {};
    int ran = 0;

    // --- What a letter does to an alignment. Only so many presses around the last one that is explained can matter.
    const auto isAgain = [&](int i) { return i < (int) presses.isAgain.size() && presses.isAgain[i]; };
    const auto spaceAt = [&](int i) { return i < (int) presses.spaces.size() ? presses.spaces[i] + (presses.spaces[i] < 0 ? presses.split : 0) : NEVER; };
    const auto window = [&](int letters) { return std::pair { std::max(0, letters - AROUND), std::min(n, letters + AROUND) }; };
    const auto extra = [&](std::array<float, LONGEST + 1> & row, int from, int to) {
        for (int i = std::max(1, from); i <= to; i++) row[i] = std::max(row[i], row[i - 1] + (isAgain(i - 1) ? presses.doubled : presses.extra));
    };
    const auto step = [&](const Alignment & a, int letter) {
        Alignment b;
        b.now.fill(NEVER);
        const float missed = letter == a.last ? presses.missedDouble : presses.missed;
        const auto [from, to] = window(a.letters + 1);
        for (int i = from; i <= to; i++) {
            b.now[i] = a.now[i] + missed;
            if (i > 0) b.now[i] = std::max(b.now[i], a.now[i - 1] + presses.letters[i - 1][letter]);
            if (i > 1 && a.last >= 0 && letter != a.last) {
                b.now[i] = std::max(b.now[i], a.before[i - 2] + presses.letters[i - 1][a.last] + presses.letters[i - 2][letter] + presses.swapped);
            }
        }
        extra(b.now, from + 1, to);
        b.before = a.now;
        b.last = letter;
        b.letters = a.letters + 1;
        return b;
    };
    // The space counts as one of the letters here.
    const auto space = [&](const Alignment & a) {
        Alignment b;
        b.now.fill(NEVER);
        b.before.fill(NEVER);
        const auto [from, to] = window(a.letters + 1);
        for (int i = from; i <= to; i++) {
            b.now[i] = a.now[i] + presses.noSpace;
            if (i > 0) b.now[i] = std::max(b.now[i], a.now[i - 1] + spaceAt(i - 1));
        }
        extra(b.now, from + 1, to);
        b.letters = a.letters + 1;
        return b;
    };
    Alignment beginning;
    beginning.now.fill(NEVER);
    beginning.before.fill(NEVER);
    beginning.now[0] = 0;
    extra(beginning.now, 1, std::min(n, AROUND));
    const auto align = [&](const std::string & text) {
        Alignment a = beginning;
        for (size_t i = 0; i < text.size();) {
            if (text[i] == ' ') { a = space(a); i++; continue; }
            const int length = std::max(1, wordCharacter(text, i));
            std::string keys;
            keysOf(text.substr(i, length), keys);
            for (const char c : keys) a = step(a, c - 'a');
            i += length;
        }
        return a;
    };
    // How far a reading has come, and how well it explains that much.
    constexpr float AHEAD = -1.3f, WIDTH = 14;
    const auto place = [&](const Alignment & a) {
        const auto [from, to] = window(a.letters);
        int at = from;
        float best = NEVER;
        for (int i = from; i <= to; i++) { const float v = a.now[i] - AHEAD * i; if (v >= best) { best = v; at = i; } }
        return at;
    };
    const auto capitals = [&](const std::string & text, bool isBeginning, int press) {
        const bool isMeant = press >= 0 && press < (int) presses.isMeant.size() && presses.isMeant[press];
        float cost = 0;
        const size_t first = text[0] == ' ' ? 1 : 0;
        for (size_t i = 0; i < text.size(); i++) {
            const auto c = (unsigned char) text[i];
            const bool isCapital = (c >= 'A' && c <= 'Z') || (c == 0xC3 && i + 1 < text.size() && (unsigned char) text[i + 1] < 0x9F);
            if (isCapital) cost += isMeant ? -100 : (isBeginning || first == 1) && i == first ? presses.capital : presses.innerCapital;
        }
        return cost;
    };

    // --- What is still true of the last time.
    int same = 0;                        // so many presses are, and what has been read out of them
    bool goesOn = s.isOpen && s.before == before && gone >= s.gone && startsWith(context, s.context) && s.beam == beam;
    if (goesOn && gone > s.gone) {
        // The first words have gone over into the context.
        const int left = gone - s.gone;
        const std::string head = context.substr(s.context.size());
        const std::string text = !head.empty() && head[0] == ' ' ? head.substr(1) : head;
        const auto cut = [&](const Stream::Reading & r) -> int {       // how many pieces that is
            if (text.empty() || r.text.size() <= text.size() || !startsWith(r.text, text) || r.text[text.size()] != ' ') return -1;
            size_t length = 0;
            for (size_t k = 0; k < r.tokens.size(); k++) {
                if (length == text.size()) return (int) k;
                length += m.pieces[r.tokens[k]].size() - (k == 0 && m.pieces[r.tokens[k]][0] == ' ' ? 1 : 0);
            }
            return -1;
        };
        std::vector<llama_token> head_;
        for (size_t i = s.reached.size(); i-- > 1 && head_.empty();) for (const auto & r : s.reached[i]) {
            const int pieces = cut(r);
            if (pieces > 0) { head_.assign(r.tokens.begin(), r.tokens.begin() + pieces); break; }
        }
        goesOn = !head_.empty() && left < (int) s.reached.size();
        if (goesOn) {
            const auto begins = [&](const std::vector<llama_token> & all) { return all.size() > head_.size() && std::equal(head_.begin(), head_.end(), all.begin()); };
            std::vector<std::vector<Stream::Reading>> reached(s.reached.size() - left);
            for (size_t i = left + 1; i < s.reached.size(); i++) for (auto & r : s.reached[i]) {
                if (cut(r) != (int) head_.size() || !begins(r.tokens)) continue;
                r.tokens.erase(r.tokens.begin(), r.tokens.begin() + head_.size());
                r.likely.erase(r.likely.begin(), r.likely.begin() + head_.size());
                r.text = r.text.substr(text.size() + 1);
                r.model = 0;
                r.capitals = 0;
                r.marks.erase(r.marks.begin(), r.marks.begin() + head_.size());
                for (size_t k = 0; k < r.tokens.size(); k++) { r.model += r.likely[k]; r.capitals += r.marks[k]; }
                reached[i - left].push_back(std::move(r));
            }
            std::map<std::vector<llama_token>, Stream::Next> next;
            for (auto & [tokens, what] : s.next) if (begins(tokens)) next[{ tokens.begin() + head_.size(), tokens.end() }] = std::move(what);
            s.reached = std::move(reached);
            s.next = std::move(next);
            if (s.shared.size() < head_.size()) {
                std::vector<llama_token> all = m.tokens;
                all.insert(all.end(), head_.begin(), head_.end());
                m.append(TEXT, all, m.tokens.size() + s.shared.size());
                ran++;
                s.shared = head_;
            }
            m.tokens.insert(m.tokens.end(), head_.begin(), head_.end());
            s.shared.erase(s.shared.begin(), s.shared.begin() + head_.size());
            m.atStart = false;
            m.known.clear();
            s.isRootKnown = false;
            s.context = context;
            s.gone = gone;
            s.presses.letters.erase(s.presses.letters.begin(), s.presses.letters.begin() + left);
            s.presses.spaces.erase(s.presses.spaces.begin(), s.presses.spaces.begin() + left);
            s.presses.isAgain.erase(s.presses.isAgain.begin(), s.presses.isAgain.begin() + left);
        }
    }
    if (goesOn && s.context == context) {
        const int most = std::min(n, (int) s.presses.letters.size());
        while (same < most && s.presses.letters[same] == presses.letters[same] && s.presses.spaces[same] == presses.spaces[same]) same++;
        same = std::min(same, (int) s.reached.size() - 1);
        // What all readings had in common may have been taken back.
        for (int i = std::max(1, same + 1 - REACH); i <= same; i++) for (const auto & r : s.reached[i]) {
            if (r.tokens.size() < s.shared.size() + 1 || !std::equal(s.shared.begin(), s.shared.end(), r.tokens.begin())) goesOn = false;
        }
        if (same < 1) goesOn = false;
    } else {
        goesOn = false;
    }
    if (!goesOn) {
        same = 0;
        m.closeStream();
        setContext(before, context);
        s.isOpen = true;
        s.isRootKnown = true;
        s.before = before;
        s.context = context;
        s.gone = gone;
        s.beam = beam;
    }
    if (n > same + 1) {
        // One press after the other: what explains all presses so far is quickly found, and nothing else is needed then.
        if (s.isCatchingUp) return {};
        s.isCatchingUp = true;
        Presses fewer = presses;
        for (int most = same + 1; most < n; most++) {
            fewer.letters.assign(presses.letters.begin(), presses.letters.begin() + most);
            fewer.spaces.assign(presses.spaces.begin(), presses.spaces.begin() + std::min((size_t) most, presses.spaces.size()));
            fewer.isMeant.assign(presses.isMeant.begin(), presses.isMeant.begin() + std::min((size_t) most, presses.isMeant.size()));
            fewer.isAgain.assign(presses.isAgain.begin(), presses.isAgain.begin() + std::min((size_t) most, presses.isAgain.size()));
            int more = 0;
            read(before, context, gone, fewer, 1, beam, &more);
            s.isCatchingUp = true;       // the first one may have begun a new stream
            ran += more;
        }
        int more = 0;
        auto out = read(before, context, gone, presses, count, beam, &more, isOver);
        s.isCatchingUp = false;
        if (runs) *runs = ran + more;
        return out;
    }
    s.presses = presses;
    s.presses.spaces.resize(n, NEVER);
    s.presses.isAgain.resize(n, 0);
    s.reached.resize(n + 1);
    for (int i = same + 1; i <= n; i++) s.reached[i].clear();
    // They are held against more presses now, or other ones.
    for (int i = std::max(1, same + 1 - REACH); i <= same; i++) for (auto & r : s.reached[i]) r.at = align(r.text);

    // --- On from there, press by press.
    struct Foretold { std::string text; float total, fingers, model; std::vector<llama_token> tokens; int letters; };
    std::map<std::string, Foretold> foretold;
    float bestTotal = NEVER;
    std::priority_queue<float, std::vector<float>, std::greater<float>> totals;
    const auto foretell = [&](Foretold && f) {
        auto & there = foretold[f.text];
        if (!there.text.empty() && there.total >= f.total) return;
        if (there.text.empty()) { totals.push(f.total); if ((int) totals.size() > count) totals.pop(); }
        bestTotal = std::max(bestTotal, f.total);
        there = std::move(f);
    };
    float bestHope = NEVER;
    // How well everything can be explained at the most by [more] letters at the most: the presses there are no letters for
    // are stray ones then.
    std::array<int, LONGEST + 1> againFrom {};
    for (int i = n; i-- > 0;) againFrom[i] = againFrom[i + 1] + (isAgain(i) ? 1 : 0);
    const auto reach = [&](const Alignment & a, int more) {
        float best = NEVER;
        const auto [from, to] = window(a.letters);
        for (int i = from; i <= to; i++) {
            const int stray = std::max(0, n - i - more), again = std::min(stray, againFrom[i]);
            best = std::max(best, a.now[i] + again * presses.doubled + (stray - again) * presses.extra);
        }
        return best;
    };
    const auto grow = [&](const Stream::Reading & from, int done, const Alignment & start, const Trie & trie, const auto & likely, const auto & hopeAt) {
        const float so = presses.trust * from.model + from.capitals;
        const auto totalBar = [&] { return std::max((int) totals.size() < count ? NEVER : totals.top(), bestTotal - WIDTH); };
        const auto readingBar = [&] { return std::max(bestHope - WIDTH, (int) s.reached[n].size() >= beam ? s.reached[n].back().score : NEVER); };
        // [press] is the one that the first letter of the piece was typed with.
        const auto walk = [&](const auto & self, int node, int press, const Alignment & a, float covered, int coveredBy) -> void {
            if (a.now[n] > covered) { covered = a.now[n]; coveredBy = a.letters; }
            const auto & pieces = trie.nodes[node].pieces;
            if (!pieces.empty()) {
                const int at = place(a);
                const bool isNew = at == n && same < n;
                for (const llama_token t : pieces) {
                    const float likelihood = likely(t), value = so + presses.trust * likelihood;
                    const bool isAnswer = !isOver && value + covered > totalBar();
                    const bool isReading = isNew && value + a.now[at] > readingBar();
                    if (!isAnswer && !isReading) continue;
                    const std::string piece = from.tokens.empty() && m.pieces[t][0] == ' ' ? m.pieces[t].substr(1) : m.pieces[t];
                    const float cost = capitals(piece, from.tokens.empty(), press);
                    if (isAnswer && value + cost + covered > totalBar()) {
                        Foretold f { from.text + piece, value + cost + covered, covered + from.capitals + cost, from.model + likelihood, from.tokens, coveredBy };
                        f.tokens.push_back(t);
                        foretell(std::move(f));
                    }
                    if (!isReading) continue;
                    Stream::Reading r { from.tokens, from.likely, from.marks, from.text + piece, from.model + likelihood, from.capitals + cost, a, value + cost + a.now[at] };
                    r.tokens.push_back(t);
                    r.likely.push_back(likelihood);
                    r.marks.push_back(cost);
                    auto & there = s.reached[at];
                    const auto twin = std::find_if(there.begin(), there.end(), [&](const auto & o) { return o.text == r.text; });
                    if (twin != there.end()) { if (twin->score >= r.score) continue; there.erase(twin); }
                    bestHope = std::max(bestHope, r.score);
                    there.insert(std::upper_bound(there.begin(), there.end(), r.score, [](float v, const auto & o) { return v > o.score; }), std::move(r));
                    if ((int) there.size() > beam) there.pop_back();
                }
            }
            // The most promising first, so that there is something to beat for the others.
            std::array<std::pair<float, int>, 26> ways;
            int count = 0;
            const float needed = std::min(readingBar(), isOver ? -NEVER : totalBar());
            for (int k = 0; k < 26; k++) {
                const int next = trie.nodes[node].next[k];
                if (next < 0) continue;
                const float likeliest = so + presses.trust * hopeAt(next);
                if (likeliest > needed) ways[count++] = { likeliest, k };
            }
            std::sort(ways.begin(), ways.begin() + count, [](const auto & x, const auto & y) { return x.first > y.first; });
            for (int w = 0; w < count; w++) {
                const auto [likeliest, k] = ways[w];
                const int next = trie.nodes[node].next[k];
                if (likeliest <= std::min(readingBar(), isOver ? -NEVER : totalBar())) break;
                const Alignment b = step(a, k);
                // What explains all presses already is an answer whatever follows. As a reading it only gets worse by that.
                const float most = reach(b, trie.height[next]);
                if ((!isOver && likeliest + std::max(covered, most) > totalBar()) || likeliest + most > readingBar()) self(self, next, node == 0 ? place(b) - 1 : press, b, covered, coveredBy);
            }
        };
        walk(walk, 0, done, start, start.now[n], start.letters);
    };
    const auto growRoot = [&] {
        if (!s.isRootKnown) {
            const float * logits = nullptr;
            // The last piece of the context once more, for what follows it.
            if (!llama_memory_seq_rm(m.memory, TEXT, (llama_pos) m.tokens.size() - 1, -1)) {
                llama_memory_seq_rm(m.memory, TEXT, -1, -1);
                logits = m.append(TEXT, m.tokens, 0);
            } else logits = m.append(TEXT, m.tokens, m.tokens.size() - 1);
            s.shared.clear();
            m.next.assign(logits, logits + m.vocabSize);
            m.nextSoftmax = softmax(m.next.data(), m.endsWord.data(), m.vocabSize);
            m.nextHopes.clear();
            s.isRootKnown = true;
            ran++;
        }
        const Trie & trie = m.atStart ? m.begunAtStart : m.begins;
        const auto likely = [&](llama_token t) { return m.next[t] - m.nextSoftmax.norm; };
        if (m.nextHopes.empty()) m.nextHopes = trie.hopes(likely);
        grow({}, 0, beginning, trie, likely, [&](int node) { return m.nextHopes[node]; });
    };
    const auto growFrom = [&](int i) {
        if (i == 0) { growRoot(); return; }
        std::vector<const Stream::Reading *> here;
        for (const auto & r : s.reached[i]) here.push_back(&r);
        ran += m.runFor(here);
        for (const auto * r : here) {
            const auto & next = m.stream.next.at(r->tokens);
            grow(*r, i, r->at, m.goesOn, [&](llama_token t) { return -0.1f * next.onward[m.onwardAt[t]]; }, [&](int node) { return -0.1f * next.onwardHopes[node]; });
            grow(*r, i, space(r->at), m.begins, [&](llama_token t) { return -0.1f * next.spaced[m.spacedAt[t]]; }, [&](int node) { return -0.1f * next.spacedHopes[node]; });
        }
    };
    if (same < n || !isOver) {
        // Whatever explained the presses before this one can take it for a stray one. From near to far, as the best readings
        // are mostly found near.
        if (n > 1) for (const auto & r : s.reached[n - 1]) bestHope = std::max(bestHope, r.score + presses.extra);
        for (const auto & r : s.reached[n]) bestHope = std::max(bestHope, r.score);
        for (int i = n - 1; i >= std::max(0, n - REACH); i--) growFrom(i);
    }
    if (isOver) {
        std::vector<const Stream::Reading *> last;
        for (int i = std::max(1, n - 3); i <= n; i++) for (const auto & r : s.reached[i]) last.push_back(&r);
        ran += m.runFor(last);
        for (const auto * r : last) {
            const float model = r->model + s.next.at(r->tokens).ending, fingers = r->at.now[n] + r->capitals;
            if (fingers > NEVER / 2) foretell({ r->text, fingers + presses.trust * model, fingers, model, r->tokens, 1 << 20 });
        }
    }
    // Nobody comes back to what is so far behind.
    for (int i = 1; i < n - REACH; i++) for (const auto & r : s.reached[i]) s.next.erase(r.tokens);

    // --- The answers.
    std::vector<Foretold> best;
    for (auto & [text, f] : foretold) best.push_back(std::move(f));
    std::sort(best.begin(), best.end(), [](const auto & a, const auto & b) { return a.total > b.total; });
    if ((int) best.size() > count) best.resize(count);
    std::vector<Decoded> out;
    for (const Foretold & f : best) {
        Decoded d { f.text, f.total, f.fingers, f.model, {}, f.text, {} };
        for (const llama_token t : f.tokens) d.pieces.push_back(m.pieces[t]);
        // The keys the text is typed with, and which character each belongs to.
        std::vector<std::pair<int, int>> keys;
        size_t end = 0;
        int character = 0;
        for (; end < f.text.size() && (int) keys.size() < f.letters; character++) {
            if (f.text[end] == ' ') { keys.push_back({ 26, character }); end++; continue; }
            const int length = std::max(1, wordCharacter(f.text, end));
            std::string typed;
            keysOf(f.text.substr(end, length), typed);
            for (const char c : typed) keys.push_back({ c - 'a', character });
            end += length;
        }
        d.begun = f.text.substr(0, end);
        if (out.empty()) {
            const int rows = (int) keys.size();
            std::vector<std::vector<float>> v(rows + 1, std::vector<float>(n + 1, NEVER));
            std::vector<std::vector<char>> how(rows + 1, std::vector<char>(n + 1, 0));
            v[0][0] = 0;
            for (int k = 0; k <= rows; k++) for (int i = 0; i <= n; i++) {
                const auto from = [&](float value, char way) { if (value > v[k][i]) { v[k][i] = value; how[k][i] = way; } };
                if (i > 0) from(v[k][i - 1] + (isAgain(i - 1) ? presses.doubled : presses.extra), 'x');
                if (k == 0) continue;
                const int key = keys[k - 1].first, last = k > 1 ? keys[k - 2].first : -1;
                from(v[k - 1][i] + (key == 26 ? presses.noSpace : key == last ? presses.missedDouble : presses.missed), 'm');
                if (i > 0) from(v[k - 1][i - 1] + (key == 26 ? spaceAt(i - 1) : presses.letters[i - 1][key]), 'h');
                if (i > 1 && k > 1 && key != 26 && last != 26 && key != last) {
                    from(v[k - 2][i - 2] + presses.letters[i - 1][last] + presses.letters[i - 2][key] + presses.swapped, 's');
                }
            }
            d.places.assign(n, -1);
            for (int k = rows, i = n; k > 0 || i > 0;) {
                const char way = how[k][i];
                if (way == 'h') { d.places[i - 1] = keys[k - 1].second; k--; i--; }
                else if (way == 's') { d.places[i - 1] = keys[k - 2].second; d.places[i - 2] = keys[k - 1].second; k -= 2; i -= 2; }
                else if (way == 'm') k--;
                else if (way == 'x') i--;
                else break;
            }
        }
        out.push_back(std::move(d));
    }
    if (runs) *runs = ran;
    return out;
}
