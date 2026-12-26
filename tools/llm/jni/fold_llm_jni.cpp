/*
 * JNI bridge to a language model running in llama.cpp (tools/llm/src/word_model.h).
 *
 * Text crosses as UTF-8 byte arrays, because JNI's own "UTF" is not UTF-8. A model that cannot be run
 * surfaces as a Java RuntimeException.
 */

#include <android/log.h>
#include <dlfcn.h>
#include <jni.h>
#include <stdlib.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"
#include "word_model.h"

namespace {

constexpr const char * TAG = "FoldLlm";

// The same CPU code compiled for several generations of processors (GGML_CPU_ALL_VARIANTS). ggml picks
// the best one by listing a folder, but an installed app's libraries stay inside the APK, where there is
// no folder to list. They can still be opened by name, so each is asked for its score that way.
constexpr const char * CPU_LIBRARIES[] = {
    "libggml-cpu-android_armv9.2_2.so", "libggml-cpu-android_armv9.2_1.so", "libggml-cpu-android_armv9.0_1.so",
    "libggml-cpu-android_armv8.6_1.so", "libggml-cpu-android_armv8.2_2.so", "libggml-cpu-android_armv8.2_1.so",
    "libggml-cpu-android_armv8.0_1.so", "libggml-cpu.so",
};

std::string loadCpu() {
    std::string best;
    int bestScore = 0;
    for (const char * name : CPU_LIBRARIES) {
        void * library = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) continue;
        const auto score = reinterpret_cast<int (*)()>(dlsym(library, "ggml_backend_score"));
        const int value = score != nullptr ? score() : 1;
        dlclose(library);
        if (value > bestScore) {
            bestScore = value;
            best = name;
        }
    }
    if (best.empty() || ggml_backend_load(best.c_str()) == nullptr) {
        throw std::runtime_error("no CPU library fits this processor");
    }
    return best;
}

// What the libraries said last, to be passed on with an error: the phone it happens on is out of reach of a
// debugger. And where the model ended up, which tells a run on the Hexagon from one that fell back.
std::string complaints, placement;

void log(ggml_log_level level, const char * text, void *) {
    const std::string line(text);
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN || line.find("ggml-hex") == 0) {
        complaints += line;
        if (complaints.size() > 1200) complaints.erase(0, complaints.size() - 1200);
    }
    if (line.find("offloaded ") != std::string::npos || line.find("Hexagon Arch") != std::string::npos
        || line.find("model buffer size") != std::string::npos) {
        placement += line;
    }
    if (level == GGML_LOG_LEVEL_ERROR) __android_log_write(ANDROID_LOG_ERROR, TAG, text);
    else if (level == GGML_LOG_LEVEL_WARN) __android_log_write(ANDROID_LOG_WARN, TAG, text);
    else if (level == GGML_LOG_LEVEL_INFO) __android_log_write(ANDROID_LOG_INFO, TAG, text);
}

void throwJava(JNIEnv * env, const char * message) {
    jclass type = env->FindClass("java/lang/RuntimeException");
    if (type != nullptr) env->ThrowNew(type, message);
}

std::string fromBytes(JNIEnv * env, jbyteArray bytes) {
    std::string out(static_cast<size_t>(env->GetArrayLength(bytes)), '\0');
    env->GetByteArrayRegion(bytes, 0, static_cast<jsize>(out.size()), reinterpret_cast<jbyte *>(out.data()));
    return out;
}

jbyteArray toBytes(JNIEnv * env, const std::string & text) {
    jbyteArray out = env->NewByteArray(static_cast<jsize>(text.size()));
    if (out != nullptr) {
        env->SetByteArrayRegion(out, 0, static_cast<jsize>(text.size()), reinterpret_cast<const jbyte *>(text.data()));
    }
    return out;
}

template <typename R, typename F>
R guarded(JNIEnv * env, R otherwise, F && work) {
    try {
        return work();
    } catch (const std::exception & e) {
        throwJava(env, (e.what() + (complaints.empty() ? "" : ": " + complaints)).c_str());
        complaints.clear();
    } catch (...) {
        throwJava(env, "unknown native error");
    }
    return otherwise;
}

// Where the model runs when that is not the CPU. The numbers are those of Processor.kt.
constexpr int GPU = 1, NPU = 2;
ggml_backend_dev_t accelerator = nullptr;

// [entry] is for a library that was not built to be loaded by ggml, as is the case with the Hexagon's in
// llama.cpp's releases: it has no ggml_backend_init, but offers the same thing under a name of its own.
ggml_backend_dev_t loadAccelerator(const char * library, const char * entry, const char * problem) {
    ggml_backend_reg_t registry = nullptr;
    if (entry == nullptr) {
        registry = ggml_backend_load(library);
    } else {
        void * handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) throw std::runtime_error(std::string(problem) + ": " + dlerror());
        const auto start = reinterpret_cast<ggml_backend_reg_t (*)()>(dlsym(handle, entry));
        if (start == nullptr) throw std::runtime_error(std::string(problem) + ": " + library + " has no " + entry);
        registry = start();
        if (registry != nullptr) ggml_backend_register(registry);
    }
    if (registry == nullptr || ggml_backend_reg_dev_count(registry) == 0) throw std::runtime_error(problem);
    return ggml_backend_reg_dev_get(registry, 0);
}

WordModel & model(jlong handle) { return *reinterpret_cast<WordModel *>(handle); }

} // namespace

#define JNI(type, name) extern "C" JNIEXPORT type JNICALL Java_dev_patrickgold_florisboard_ime_nlp_llm_LanguageModelNative_##name

// Loads the processor code, once per process, and says what was found. [cache] is a folder where the GPU
// driver's compiled programs are kept, since compiling them takes long; [libraries] is where the app's own
// libraries lie as files, from where the Hexagon fetches its half of the code; [power] is its power mode.
JNI(jbyteArray, start)(JNIEnv * env, jclass, jint processor, jbyteArray cache, jbyteArray libraries, jbyteArray power) {
    return guarded<jbyteArray>(env, nullptr, [&] {
        llama_log_set(log, nullptr);
        std::string info = loadCpu();
        if (processor == GPU) {
            setenv("GGML_OPENCL_KERNEL_CACHE_DIR", fromBytes(env, cache).c_str(), 1);
            accelerator = loadAccelerator("libggml-opencl.so", nullptr, "this phone offers apps no OpenCL that llama.cpp supports");
        } else if (processor == NPU) {
            setenv("ADSP_LIBRARY_PATH", fromBytes(env, libraries).c_str(), 1);
            setenv("GGML_HEXAGON_POWER_MODE", fromBytes(env, power).c_str(), 1);
            // With it Qwen3.5 answers nonsense: https://github.com/ggml-org/llama.cpp/issues/32994
            setenv("GGML_HEXAGON_HOSTBUF", "0", 1);
            accelerator = loadAccelerator("libggml-hexagon.so", "ggml_backend_hexagon_reg", "the Hexagon cannot be used by this app");
        }
        if (accelerator != nullptr) {
            info += std::string("; ") + ggml_backend_dev_name(accelerator) + " " + ggml_backend_dev_description(accelerator);
        }
        llama_backend_init();
        return toBytes(env, info + "; " + llama_print_system_info());
    });
}

// Where the last loaded model lies, in llama.cpp's words.
JNI(jbyteArray, placement)(JNIEnv * env, jclass) { return toBytes(env, placement); }

JNI(jlong, load)(JNIEnv * env, jclass, jbyteArray path, jint threads, jbyteArray hint) {
    return guarded<jlong>(env, 0, [&] {
        placement.clear();
        WordModelParams params;
        params.path = fromBytes(env, path);
        params.device = accelerator;
        params.threads = threads;
        params.hint = fromBytes(env, hint);
        return reinterpret_cast<jlong>(new WordModel(params));
    });
}

JNI(void, free)(JNIEnv *, jclass, jlong handle) { delete reinterpret_cast<WordModel *>(handle); }

JNI(void, setContext)(JNIEnv * env, jclass, jlong handle, jbyteArray text) {
    guarded<int>(env, 0, [&] { model(handle).setContext(fromBytes(env, text)); return 0; });
}

// {index of the best word, its score, the score of the word at [keep], how many were looked at in full}, and
// then the score of every word, NaN for those that were not.
JNI(jfloatArray, choose)(JNIEnv * env, jclass, jlong handle, jobjectArray words, jfloatArray evidence, jfloat weight, jint keep) {
    return guarded<jfloatArray>(env, nullptr, [&] {
        std::vector<std::string> list;
        const jsize count = env->GetArrayLength(words);
        for (jsize i = 0; i < count; i++) {
            auto word = static_cast<jbyteArray>(env->GetObjectArrayElement(words, i));
            list.push_back(fromBytes(env, word));
            env->DeleteLocalRef(word);
        }
        std::vector<float> weights(count);
        if (env->GetArrayLength(evidence) != count) throw std::runtime_error("one piece of evidence per word");
        env->GetFloatArrayRegion(evidence, 0, count, weights.data());
        const WordModel::Choice choice = model(handle).choose(list, weights, weight, keep);
        std::vector<jfloat> values = { (jfloat) choice.best, choice.score, choice.keptScore, (jfloat) choice.evaluated };
        values.insert(values.end(), choice.scores.begin(), choice.scores.end());
        jfloatArray out = env->NewFloatArray((jsize) values.size());
        if (out != nullptr) env->SetFloatArrayRegion(out, 0, (jsize) values.size(), values.data());
        return out;
    });
}

// The first piece of every word, one word per line in [words]: as it would follow the text, or with [atStart]
// where nothing stands in front of it.
JNI(jintArray, firstPieces)(JNIEnv * env, jclass, jlong handle, jbyteArray words, jboolean atStart) {
    return guarded<jintArray>(env, nullptr, [&] {
        const std::string text = fromBytes(env, words);
        std::vector<std::string> list;
        for (size_t from = 0; from < text.size();) {
            const size_t to = std::min(text.find('\n', from), text.size());
            list.push_back(text.substr(from, to - from));
            from = to + 1;
        }
        const std::vector<int> pieces = model(handle).firstPieces(list, atStart);
        jintArray out = env->NewIntArray((jsize) pieces.size());
        if (out != nullptr) env->SetIntArrayRegion(out, 0, (jsize) pieces.size(), pieces.data());
        return out;
    });
}

// How likely each of [pieces] is to come next, as its negative logarithm in eighths, 255 for everything beyond:
// a dictionary's worth of them has to fit into one message between two processes.
JNI(jbyteArray, expect)(JNIEnv * env, jclass, jlong handle, jintArray pieces) {
    return guarded<jbyteArray>(env, nullptr, [&] {
        std::vector<int> list(env->GetArrayLength(pieces));
        env->GetIntArrayRegion(pieces, 0, (jsize) list.size(), list.data());
        const std::vector<float> logs = model(handle).expect(list);
        std::vector<jbyte> bytes(logs.size());
        for (size_t i = 0; i < logs.size(); i++) bytes[i] = (jbyte) (int) std::min(255.0f, std::max(0.0f, -8.0f * logs[i] + 0.5f));
        jbyteArray out = env->NewByteArray((jsize) bytes.size());
        if (out != nullptr) env->SetByteArrayRegion(out, 0, (jsize) bytes.size(), bytes.data());
        return out;
    });
}

JNI(jboolean, isAtStart)(JNIEnv *, jclass, jlong handle) { return model(handle).atStart(); }

// The log-probability of each word, its end included.
JNI(jfloatArray, score)(JNIEnv * env, jclass, jlong handle, jobjectArray words) {
    return guarded<jfloatArray>(env, nullptr, [&] {
        std::vector<std::string> list;
        const jsize count = env->GetArrayLength(words);
        for (jsize i = 0; i < count; i++) {
            auto word = static_cast<jbyteArray>(env->GetObjectArrayElement(words, i));
            list.push_back(fromBytes(env, word));
            env->DeleteLocalRef(word);
        }
        const std::vector<float> scores = model(handle).score(list);
        jfloatArray out = env->NewFloatArray(count);
        if (out != nullptr) env->SetFloatArrayRegion(out, 0, count, scores.data());
        return out;
    });
}

// The text before the cursor, with [before] in front of it, which stays while the text changes.
JNI(void, setConversation)(JNIEnv * env, jclass, jlong handle, jbyteArray before, jbyteArray text) {
    guarded<int>(env, 0, [&] { model(handle).setContext(fromBytes(env, before), fromBytes(env, text)); return 0; });
}

// The texts that explain a stream of presses best (WordModel::read). [letters] holds 26 log-probabilities for every press,
// [spaces] one. First comes how often the model was run, then a line for every text, best first: the text, as much of it as
// was pressed, its score, the parts of the fingers and of the model in it, which character each press stands for, with
// spaces between them, and its pieces, all with tabs between them.
JNI(jobjectArray, read)(JNIEnv * env, jclass, jlong handle, jbyteArray before, jbyteArray context, jint gone, jfloatArray letters, jfloatArray spaces, jbooleanArray again, jbooleanArray meant, jboolean isOver, jint count, jint beam) {
    return guarded<jobjectArray>(env, nullptr, [&] {
        WordModel::Presses presses;
        std::vector<float> flat(env->GetArrayLength(letters));
        env->GetFloatArrayRegion(letters, 0, (jsize) flat.size(), flat.data());
        std::vector<jboolean> repeats(env->GetArrayLength(again));
        env->GetBooleanArrayRegion(again, 0, (jsize) repeats.size(), repeats.data());
        presses.spaces.resize(env->GetArrayLength(spaces));
        env->GetFloatArrayRegion(spaces, 0, (jsize) presses.spaces.size(), presses.spaces.data());
        std::vector<jboolean> sure(env->GetArrayLength(meant));
        env->GetBooleanArrayRegion(meant, 0, (jsize) sure.size(), sure.data());
        presses.isMeant.assign(sure.begin(), sure.end());
        if (flat.size() != 26 * repeats.size() || presses.spaces.size() != repeats.size() || sure.size() != repeats.size()) throw std::runtime_error("26 letters and a space per press");
        presses.letters.resize(repeats.size());
        for (size_t i = 0; i < flat.size(); i++) presses.letters[i / 26][i % 26] = flat[i];
        presses.isAgain.assign(repeats.begin(), repeats.end());
        presses.noSpace = -8;
        int runs = 0;
        const auto texts = model(handle).read(fromBytes(env, before), fromBytes(env, context), gone, presses, count, beam, &runs, isOver);
        jobjectArray out = env->NewObjectArray(static_cast<jsize>(texts.size() + 1), env->FindClass("[B"), nullptr);
        const auto put = [&](size_t i, const std::string & text) {
            jbyteArray line = toBytes(env, text);
            env->SetObjectArrayElement(out, static_cast<jsize>(i), line);
            env->DeleteLocalRef(line);
        };
        if (out == nullptr) return out;
        put(0, std::to_string(runs));
        for (size_t i = 0; i < texts.size(); i++) {
            std::string line = texts[i].text + "\t" + texts[i].begun + "\t" + std::to_string(texts[i].total) + "\t"
                + std::to_string(texts[i].fingers) + "\t" + std::to_string(texts[i].model) + "\t";
            for (size_t k = 0; k < texts[i].places.size(); k++) line += (k > 0 ? " " : "") + std::to_string(texts[i].places[k]);
            for (const std::string & piece : texts[i].pieces) line += "\t" + piece;
            put(i + 1, line);
        }
        return out;
    });
}

JNI(jboolean, readAhead)(JNIEnv * env, jclass, jlong handle) {
    return guarded<jboolean>(env, JNI_FALSE, [&] { return (jboolean) model(handle).readAhead(); });
}

JNI(jobjectArray, predict)(JNIEnv * env, jclass, jlong handle, jint count, jint paths, jint steps) {
    return guarded<jobjectArray>(env, nullptr, [&] {
        const std::vector<std::string> words = model(handle).predict(count, paths, steps);
        jobjectArray out = env->NewObjectArray(static_cast<jsize>(words.size()), env->FindClass("[B"), nullptr);
        for (size_t i = 0; out != nullptr && i < words.size(); i++) {
            jbyteArray word = toBytes(env, words[i]);
            env->SetObjectArrayElement(out, static_cast<jsize>(i), word);
            env->DeleteLocalRef(word);
        }
        return out;
    });
}
