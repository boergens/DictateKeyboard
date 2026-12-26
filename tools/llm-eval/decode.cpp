// Reads words out of presses with a language model alone: no dictionary, no language named (WordModel::decode).
//
// stdin:  first {"keys": {"q": [x, y], ...}}, where the keys are, then an object per line: {"text": what stands before the
//         word, "keys": the letters hit, "points": [x, y, ...] in widths of a key, "open": whether more are to come}
// stdout: a line for each: {"words": [[word, total, fingers, model, [pieces]], ...], "runs": how often the model was run}
//         what may stand in front of the text for good is in "before"
//         where the space bar is may be in "bar" of the first line: its left end, its right end, and how high its middle is
// usage:  decode <model.gguf> <gpu: 0 or 1> <hint> [beam] [trust] [cost of a capital nobody typed] [of a missed space] [of an apostrophe] [of a space nobody pressed]
#include "json.hpp"
#include "llama.h"
#include "word_model.h"

#include <chrono>
#include <cmath>
#include <iostream>

using json = nlohmann::json;

int main(int argc, char ** argv) {
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text; }, nullptr);
    llama_backend_init();
    WordModelParams params;
    params.path = argv[1];
    params.gpu = std::atoi(argv[2]) != 0;
    params.hint = argv[3];
    // As in the app, unless one wants to see what happens when it gets tight.
    if (const char * tokens = std::getenv("CONTEXT_TOKENS")) params.contextTokens = std::atoi(tokens);
    const int beam = argc > 4 ? std::atoi(argv[4]) : 12;
    WordModel::Presses costs;
    if (argc > 5) costs.trust = (float) std::atof(argv[5]);
    if (argc > 6) costs.capital = (float) std::atof(argv[6]);
    if (argc > 7) costs.split = (float) std::atof(argv[7]);
    if (argc > 8) costs.mark = (float) std::atof(argv[8]);
    if (argc > 9) costs.noSpace = (float) std::atof(argv[9]);
    float scatter = 0.07f, change = -1, letter = -10;
    WordModel model(params);
    std::string line;
    std::getline(std::cin, line);
    std::array<std::pair<float, float>, 26> centres;
    const json head = json::parse(line), keys = head["keys"];
    const std::vector<float> bar = head.value("bar", std::vector<float>());
    for (int k = 0; k < 26; k++) { const auto p = keys[std::string(1, (char) ('a' + k))]; centres[k] = { p[0], p[1] }; }
    const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double reading = 0, decoding = 0;
    int lines = 0, runs = 0;
    for (; std::getline(std::cin, line); lines++) {
        const json in = json::parse(line);
        const std::string typed = in["keys"];
        const std::vector<float> points = in["points"];
        WordModel::Presses presses = costs;
        for (size_t i = 0; i < typed.size(); i++) {
            std::array<float, 26> row;
            const auto distance = [&](int k) { const float dx = centres[k].first - points[2 * i], dy = centres[k].second - points[2 * i + 1]; return dx * dx + dy * dy; };
            float nearest = 1e9f;
            for (int k = 0; k < 26; k++) nearest = std::min(nearest, distance(k));
            for (int k = 0; k < 26; k++) row[k] = typed[i] == 'a' + k ? 0.0f : std::max(change - (distance(k) - nearest) / (2 * scatter), letter);
            presses.letters.push_back(row);
            if (!bar.empty()) {
                const float x = points[2 * i], y = points[2 * i + 1], dx = std::max({ bar[0] - x, x - bar[1], 0.0f }), dy = y - bar[2];
                const float space = std::min(change - (dx * dx + dy * dy - nearest) / (2 * scatter), 0.0f);
                const bool isSpace = typed[i] == ' ';
                presses.spaces.push_back(isSpace ? 0 : space > letter ? space : -1e9f);
                // How well the bar was hit is only said by the height.
                if (isSpace) for (int k = 0; k < 26; k++) presses.letters.back()[k] = std::max(change - std::max(distance(k) - dy * dy, 0.0f) / (2 * scatter), letter);
            }
            presses.isAgain.push_back(i > 0 && typed[i] == typed[i - 1]);
            // The last so many were typed again.
            presses.isMeant.push_back((int) (typed.size() - i) <= in.value("meant", 0));
            if (presses.isMeant.back()) { for (int k = 0; k < 26; k++) presses.letters.back()[k] = typed[i] == 'a' + k ? 0 : -15; if (!presses.spaces.empty() && typed[i] != ' ') presses.spaces.back() = -1e9f; }
        }
        // What the app itself makes of the touches (StreamReaderReplayTest), instead of the points.
        if (in.contains("evidence")) {
            const json & e = in["evidence"];
            const std::vector<float> letters = e["letters"], spaces = e["spaces"];
            const std::vector<bool> again = e["again"], meant = e["meant"];
            presses.letters.clear(); presses.spaces = spaces; presses.isAgain.assign(again.begin(), again.end()); presses.isMeant.assign(meant.begin(), meant.end());
            for (size_t i = 0; i < spaces.size(); i++) { std::array<float, 26> row; std::copy_n(letters.begin() + i * 26, 26, row.begin()); presses.letters.push_back(row); }
        }
        const double t0 = now();
        if (!in.value("stream", false)) model.setContext(in.value("before", ""), in["text"]);
        const double t1 = now();
        int ran = 0;
        const bool isStream = in.value("stream", false);
        const auto words = isStream ? model.read(in.value("before", ""), in["text"], in.value("gone", 0), presses, 6, beam, &ran, !in.value("open", false)) : model.decode(presses, 6, beam, &ran, !in.value("open", false));
        const double t2 = now();
        reading += t1 - t0; decoding += t2 - t1; runs += ran;
        json out = json::array();
        for (const auto & w : words) out.push_back({ w.text, w.total, w.fingers, w.model, w.pieces, w.begun, w.places });
        const double t3 = now();
        const bool isAhead = isStream && model.readAhead();
        std::cout << json{{"words", out}, {"runs", ran}, {"ms", t2 - t1}, {"ahead", isAhead ? now() - t3 : 0}}.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
    std::cerr << lines << " words; ms each: reading " << reading / lines << ", decoding " << decoding / lines << " in " << (double) runs / lines << " runs\n";
}
