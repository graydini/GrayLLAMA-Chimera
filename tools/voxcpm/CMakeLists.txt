# VoxCPM voice engine, vendored from VoxCPM.cpp and compiled against this
# repository's ggml so the LLM and the voice model share one backend registry,
# one CUDA context and one binary.

add_library(voxcpm STATIC
    miniaudio/miniaudio.c
    src/audio_io.cpp
    src/audio-vae.cpp
    src/backend.cpp
    src/components.cpp
    src/context.cpp
    src/fsq.cpp
    src/graph-cache.cpp
    src/imatrix.cpp
    src/localenc.cpp
    src/locdit.cpp
    src/minicpm.cpp
    src/output.cpp
    src/quantize.cpp
    src/runtime.cpp
    src/server_common.cpp
    src/state.cpp
    src/tokenizer.cpp
    src/unified_cfm.cpp
    src/voxcpm.cpp
    src/weight-store.cpp
)

target_include_directories(voxcpm
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/miniaudio
        ${CMAKE_SOURCE_DIR}/vendor
)

target_link_libraries(voxcpm
    PUBLIC
        ggml
        Threads::Threads
)

set_target_properties(voxcpm PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

target_compile_definitions(voxcpm
    PUBLIC
        VOXCPM_ENABLE_MP3=0
        VOXCPM_ENABLE_OPUS=0
)
