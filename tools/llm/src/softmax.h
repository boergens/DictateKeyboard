#pragma once

// One pass over a model's output for one position. [mask] holds 1 for every token that ends a word.
struct Softmax {
    float norm;   // log of the sum of exp(logits): logits[t] - norm is the log-probability of t
    float ending; // log-probability that the word ends here
};

Softmax softmax(const float * logits, const float * mask, int n);
