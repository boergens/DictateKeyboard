# libfold_llm.so: llama.cpp (MIT) behind our own word scoring and JNI bridge. Configured and built by
# build-android.sh; not part of the Gradle build, so an app build never recompiles llama.cpp.

cmake_minimum_required(VERSION 3.22)
project(fold_llm C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT LLAMA_SOURCE_DIR)
  message(FATAL_ERROR "LLAMA_SOURCE_DIR must point at llama.cpp")
endif()
add_subdirectory(${LLAMA_SOURCE_DIR} llama)

add_library(fold_llm SHARED
  jni/fold_llm_jni.cpp
  src/word_model.cpp
  src/softmax.cpp
)
target_include_directories(fold_llm PRIVATE src)
target_link_libraries(fold_llm PRIVATE llama ggml log)
target_link_options(fold_llm PRIVATE -Wl,--gc-sections -Wl,-z,max-page-size=16384)
# What a compiler needs to be told before it may add up numbers in any order, and so several at a time.
set_source_files_properties(src/softmax.cpp PROPERTIES COMPILE_OPTIONS
  "-O3;-fassociative-math;-fno-signed-zeros;-fno-trapping-math;-fno-math-errno")
