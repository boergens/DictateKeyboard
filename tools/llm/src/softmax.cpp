// In a file of its own because it is compiled to be vectorised (see CMakeLists.txt): Gemma knows 262,144
// tokens, and with the obvious std::exp this loop costs more than the model does.
#include "softmax.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

// exp(x) for x <= 0, to about 2e-7 relative (Cephes' polynomial).
static inline float expNegative(float x) {
    x = std::max(x, -87.0f);
    const float n = std::floor(x * 1.44269504088896341f + 0.5f);
    x -= n * 0.693359375f;
    x -= n * -2.12194440e-4f;
    float y = 1.9875691500e-4f;
    y = y * x + 1.3981999507e-3f;
    y = y * x + 8.3334519073e-3f;
    y = y * x + 4.1665795894e-2f;
    y = y * x + 1.6666665459e-1f;
    y = y * x + 5.0000001201e-1f;
    y = y * x * x + x + 1.0f;
    const int32_t bits = ((int32_t) n + 127) << 23;
    float power;
    std::memcpy(&power, &bits, sizeof power);
    return y * power;
}

Softmax softmax(const float * logits, const float * mask, int n) {
    float top = logits[0];
    for (int i = 1; i < n; i++) top = std::max(top, logits[i]);
    float sum = 0, end = 0;
    for (int i = 0; i < n; i++) {
        const float p = expNegative(logits[i] - top);
        sum += p;
        end += p * mask[i];
    }
    return { top + std::log(sum), std::log(std::max(end / sum, 1e-12f)) };
}
