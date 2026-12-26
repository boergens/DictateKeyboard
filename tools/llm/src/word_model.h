// Asks a language model about words: how well each of a few candidates continues a text, and which words
// it expects next. The same code runs in the app (jni/) and on a computer (tools/llm-eval), so what is
// measured on a desk is what the phone does.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

struct ggml_backend_device;

struct WordModelParams {
    std::string path;
    // Run on whatever llama.cpp finds besides the CPU, or on [device] and nothing else.
    bool gpu = false;
    ggml_backend_device * device = nullptr;
    int threads = 4;
    // Put in front of every text, e.g. what kind of text it is. Computed once and kept.
    std::string hint;
    // Has to hold what was written before, up to 16,000 characters, and what is read behind it.
    int contextTokens = 8192;
};

class WordModel {
public:
    // Both throw std::runtime_error, and so does everything below when the model cannot be run.
    explicit WordModel(const WordModelParams & params);
    ~WordModel();

    // The text before the cursor. Cheap when it only grew since the last call.
    void setContext(const std::string & text) { setContext("", text); }

    // The same with something in front of it that stays while the text changes, what was written before in the same
    // conversation for one: after a change the model only goes back to where [before] ends.
    void setContext(const std::string & before, const std::string & text);

    // For each word, the log-probability that it comes next *and ends there*. Without the second half
    // "the" would win over "then" merely for being its beginning.
    std::vector<float> score(const std::vector<std::string> & words);

    struct Choice {
        int best = -1;
        float score = 0;      // of the best word
        float keptScore = 0;  // of the word that was asked for by [keep]
        int evaluated = 0;    // how many words had to be looked at in full
        std::vector<float> scores; // of all words, NaN for those that were out of the race before that
    };

    // The word with the highest weight * score(word) + evidence[word], and nothing about the others, which
    // is what makes it cheap: a word is never likelier than its first piece, and how likely every first
    // piece is, is known before anything is computed. Most candidates are out of the race there.
    // The word at [keep], if any, is scored in any case.
    Choice choose(const std::vector<std::string> & words, const std::vector<float> & evidence, float weight, int keep = -1);

    // The first piece of each word, as it would follow the text ([atStart]: with nothing in front of it).
    std::vector<int> firstPieces(const std::vector<std::string> & words, bool atStart) const;

    // How likely each of these pieces is to come next. Costs nothing: it is known since the text was read. With
    // it a whole dictionary can be weighed at once, each word by how it begins.
    std::vector<float> expect(const std::vector<int> & pieces) const;

    // Whether nothing stands in front of the next word, or a line break.
    bool atStart() const;

    // The most likely next words, best first. [paths] first pieces are followed for up to [steps] more.
    std::vector<std::string> predict(int count, int paths = 12, int steps = 6);

    // What the fingers did for one word, as the model gets to see it: how likely each press was meant for each letter,
    // as log-probabilities, and what else can go wrong. No dictionary is involved, and no language named.
    struct Presses {
        std::vector<std::array<float, 26>> letters;
        std::vector<char> isAgain;   // whether the press hit the same key as the one before it
        std::vector<float> spaces;   // how likely it was meant for the space bar, 0 if that was hit; empty if there are no spaces
        std::vector<char> isMeant;   // whether it was typed again after it had come out wrong: a small letter is one then
        float missed = -8, missedDouble = -6, extra = -9, doubled = -6, swapped = -7;
        float trust = 0.8f;          // how much of the model's own opinion counts
        // A capital nobody typed. The first one costs nothing, German wants them; "PARTY" is only ever the model's idea.
        float capital = 0, innerCapital = -5;
        float split = -2;            // that there are two words where one was typed, on top of what the press says
        float noSpace = -1e9f;       // a space that nobody pressed
        float mark = 0;              // an apostrophe nobody typed
    };

    struct Decoded {
        std::string text;
        float total, fingers, model;
        std::vector<std::string> pieces;
        std::string begun;           // as much of the text as the presses account for
        std::vector<int> places;     // see read()
    };

    // Spells the words that explain the presses best, piece by piece: every piece of the model's vocabulary is held
    // against the presses it would account for, and the most promising [beam] are followed. Best first. [runs] tells how
    // often the model had to be run for it, the text itself not counted.
    // While the word is still being typed ([isOver] false) it is what the presses may become: they only have to explain the
    // beginning of a word, and the rest of it is foretold.
    std::vector<Decoded> decode(const Presses & presses, int count, int beam = 12, int * runs = nullptr, bool isOver = true);

    // The same for a stream of presses, whose words nobody has told apart: the space bar is a key like the others, to be hit
    // and missed like them (Presses::spaces). It goes from press to press and keeps the [beam] best readings of each
    // beginning, so that only what has come equally far is compared.
    //
    // To be asked again with every press: it goes on from what it knows. [context] is what stands before the first press.
    // When the text gets too long to be kept open, its first words go there, and [gone] says how many presses have gone
    // with them since the stream began. A few of the last presses may also be taken back.
    //
    // The first answer has in [places] which character of [begun] each press accounts for, -1 for none.
    std::vector<Decoded> read(const std::string & before, const std::string & context, int gone, const Presses & presses, int count, int beam = 6, int * runs = nullptr, bool isOver = false);

    // What the next press will need, found out before it comes. True if the model had to be run for it.
    bool readAhead();

    static int pressesAtMost();

    int contextLength() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
