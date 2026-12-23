// The model as a partner for a simulation that types: answers one question after the other.
//
// usage:  oracle <model.gguf> <gpu: 0 or 1> <hint> <words.txt>
// stdout: first int32 words, int32 pieces, then for each word its piece after a space, with a capital after a
//         space, and with a capital at the start (int32 each). Then, for each line of stdin,
//         "E<tab>text"           a byte, 1 at the start, and a byte for each piece: -8 * log-probability
//         "S<tab>text<tab>word<tab>word..."   a float32 for each word: its log-probability, its end included
#include "llama.h"
#include "word_model.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <unordered_map>

static std::string capital(std::string word) {
    const auto c = (unsigned char) word[0];
    if (c >= 'a' && c <= 'z') word[0] = (char) (c - 32);
    else if (c == 0xC3 && word.size() > 1 && (unsigned char) word[1] >= 0xA0 && (unsigned char) word[1] != 0xB7) word[1] = (char) ((unsigned char) word[1] - 32);
    return word;
}

int main(int argc, char ** argv) {
    if (argc < 5) return 1;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text; }, nullptr);
    llama_backend_init();
    WordModelParams params;
    params.path = argv[1];
    params.gpu = std::atoi(argv[2]) != 0;
    params.hint = argv[3];
    WordModel model(params);
    std::vector<std::string> words, capitals;
    std::ifstream in(argv[4]);
    for (std::string line; std::getline(in, line);) { words.push_back(line); capitals.push_back(capital(line)); }
    std::unordered_map<int, int> places;
    std::vector<int> pieces, map = { (int) words.size(), 0 };
    for (int variant = 0; variant < 3; variant++) {
        for (const int piece : model.firstPieces(variant == 0 ? words : capitals, variant == 2)) {
            const auto [at, isNew] = places.try_emplace(piece, (int) pieces.size());
            if (isNew) pieces.push_back(piece);
            map.push_back(at->second);
        }
    }
    map[1] = (int) pieces.size();
    fwrite(map.data(), sizeof(int), map.size(), stdout);
    fflush(stdout);
    for (std::string line; std::getline(std::cin, line);) {
        std::vector<std::string> parts;
        for (size_t from = 0; from <= line.size();) {
            const size_t to = std::min(line.find('\t', from), line.size());
            parts.push_back(line.substr(from, to - from));
            from = to + 1;
        }
        model.setContext(parts.at(1));
        if (parts[0] == "E") {
            const auto logs = model.expect(pieces);
            std::vector<unsigned char> bytes = { (unsigned char) (model.atStart() ? 1 : 0) };
            for (const float l : logs) bytes.push_back((unsigned char) std::min(255.0f, std::max(0.0f, -8 * l + 0.5f)));
            fwrite(bytes.data(), 1, bytes.size(), stdout);
        } else {
            const auto scores = model.score({ parts.begin() + 2, parts.end() });
            fwrite(scores.data(), sizeof(float), scores.size(), stdout);
        }
        fflush(stdout);
    }
}
