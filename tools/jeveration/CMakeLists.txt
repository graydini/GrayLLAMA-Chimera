set(TARGET llama-openmagvit2)
add_executable(${TARGET} openmagvit2_main.cpp openmagvit2.cpp)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
