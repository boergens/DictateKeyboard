// Asks a language model how well each candidate word continues a text, and which words it expects next.
//
// stdin:  one JSON object per line: {"context": "...", "words": ["...", ...]}
// stdout: the same lines with {"lp": {word: log-probability}, "next": [most likely next words]}
// usage:  score <model.gguf> [gpu: 0 or 1] [hint] [paths] [steps]
//
// The work is done by tools/llm/src, which is also what the app runs.
#include "json.hpp"
#include "llama.h"
#include "word_model.h"

#include <algorithm>
#include <chrono>
#include <iostream>

using json = nlohmann::json;

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text; }, nullptr);
    llama_backend_init();
    WordModelParams params;
    params.path = argv[1];
    params.gpu = argc <= 2 || std::atoi(argv[2]) != 0;
    params.hint = argc > 3 ? argv[3] : "";
    const int paths = argc > 4 ? std::atoi(argv[4]) : 12, steps = argc > 5 ? std::atoi(argv[5]) : 6;
    WordModel model(params);

    auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double context = 0, scoring = 0, choosing = 0, predicting = 0;
    int lines = 0, wrong = 0, evaluated = 0;
    for (std::string line; std::getline(std::cin, line); lines++) {
        const json in = json::parse(line);
        const std::vector<std::string> words = in["words"];
        const double t0 = now();
        model.setContext(in["context"]);
        const double t1 = now();
        const auto scores = model.score(words);
        const double t2 = now();
        // What the keyboard asks instead, which has to come to the same word.
        const auto choice = model.choose(words, std::vector<float>(words.size(), 0.0f), 1.0f);
        choosing += now() - t2;
        evaluated += choice.evaluated;
        const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
        if (scores[best] - scores[choice.best] > 0.05f) {
            std::cerr << "chose " << words[choice.best] << " over " << words[best] << " after: " << in["context"] << "\n";
            wrong++;
        }
        const double t2b = now();
        const auto next = model.predict(5, paths, steps);
        const double t3 = now();
        context += t1 - t0; scoring += t2 - t1; predicting += t3 - t2b;
        json lp = json::object();
        for (size_t i = 0; i < words.size(); i++) lp[words[i]] = scores[i];
        // A predicted word may end in the middle of a character, which JSON cannot hold.
        std::cout << json{{"context", in["context"]}, {"lp", lp}, {"next", next}}.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    }
    std::cerr << lines << " texts; ms each: reading " << context / lines << ", scoring " << scoring / lines
              << ", choosing " << choosing / lines << " (" << (double) evaluated / lines << " words in full, " << wrong << " times wrong), predicting " << predicting / lines << "\n";
}
