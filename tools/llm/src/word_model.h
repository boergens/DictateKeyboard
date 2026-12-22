// Asks a language model about words: how well each of a few candidates continues a text, and which words
// it expects next. The same code runs in the app (jni/) and on a computer (tools/llm-eval), so what is
// measured on a desk is what the phone does.
#pragma once

#include <memory>
#include <string>
#include <vector>

struct WordModelParams {
    std::string path;
    bool gpu = false;
    int threads = 4;
    // Put in front of every text, e.g. what kind of text it is. Computed once and kept.
    std::string hint;
    int contextTokens = 2048;
};

class WordModel {
public:
    // Both throw std::runtime_error, and so does everything below when the model cannot be run.
    explicit WordModel(const WordModelParams & params);
    ~WordModel();

    // The text before the cursor. Cheap when it only grew since the last call.
    void setContext(const std::string & text);

    // For each word, the log-probability that it comes next *and ends there*. Without the second half
    // "the" would win over "then" merely for being its beginning.
    std::vector<float> score(const std::vector<std::string> & words);

    // The most likely next words, best first. [paths] first pieces are followed for up to [steps] more.
    std::vector<std::string> predict(int count, int paths = 12, int steps = 6);

    int contextLength() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
