// What a model expects next, for a whole dictionary at once: how likely the first piece of every word is.
//
// usage:  expect <model.gguf> <gpu: 0 or 1> <hint> <words.txt> <contexts.txt> <out>
// writes  <out>.map  int32: words, pieces, then for each word its piece after a space, at the start, and the same
//                    two for the word with a capital
//         <out>.lp   float32: for each context, whether it is at the start, then a log-probability per piece
#include "llama.h"
#include "word_model.h"

#include <chrono>
#include <fstream>
#include <iostream>
#include <unordered_map>

static std::vector<std::string> lines(const char * path) {
    std::ifstream in(path);
    std::vector<std::string> out;
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
}

// The first letter as a capital. Only what the keyboard's languages begin a word with.
static std::string capital(std::string word) {
    const auto c = (unsigned char) word[0];
    if (c >= 'a' && c <= 'z') word[0] = (char) (c - 32);
    else if (c == 0xC3 && word.size() > 1 && (unsigned char) word[1] >= 0xA0 && (unsigned char) word[1] != 0xB7) word[1] = (char) ((unsigned char) word[1] - 32);
    return word;
}

int main(int argc, char ** argv) {
    if (argc < 7) return 1;
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text; }, nullptr);
    llama_backend_init();
    WordModelParams params;
    params.path = argv[1];
    params.gpu = std::atoi(argv[2]) != 0;
    params.hint = argv[3];
    WordModel model(params);
    const auto words = lines(argv[4]), contexts = lines(argv[5]);
    std::vector<std::string> capitals;
    for (const auto & word : words) capitals.push_back(capital(word));

    const auto start = std::chrono::steady_clock::now();
    std::unordered_map<int, int> places;
    std::vector<int> pieces, map;
    for (const std::vector<std::string> * list : { &words, (const std::vector<std::string> *) &capitals }) for (const bool atStart : { false, true }) {
        for (const int piece : model.firstPieces(*list, atStart)) {
            const auto [at, isNew] = places.try_emplace(piece, (int) pieces.size());
            if (isNew) pieces.push_back(piece);
            map.push_back(at->second);
        }
    }
    std::cerr << words.size() << " words, " << pieces.size() << " pieces, "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
    const std::string out = argv[6];
    std::ofstream mapFile(out + ".map", std::ios::binary), lpFile(out + ".lp", std::ios::binary);
    const int head[] = { (int) words.size(), (int) pieces.size() };
    mapFile.write((const char *) head, sizeof head);
    mapFile.write((const char *) map.data(), (std::streamsize) (map.size() * sizeof(int)));
    for (const auto & context : contexts) {
        model.setContext(context);
        auto lp = model.expect(pieces);
        lp.insert(lp.begin(), model.atStart() ? 1.0f : 0.0f);
        lpFile.write((const char *) lp.data(), (std::streamsize) (lp.size() * sizeof(float)));
    }
    std::cerr << contexts.size() << " contexts\n";
}
