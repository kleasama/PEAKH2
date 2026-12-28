# PEAKMOM: the installed package, else fetch, build and install in the build tree.
find_package(peakmom 1.1 QUIET HINTS ${PROJECT_SOURCE_DIR}/deps/peakmom)
if(NOT peakmom_FOUND)
  include(FetchContent)
  FetchContent_Declare(peakmom
    GIT_REPOSITORY https://github.com/kleasama/peakmom
    GIT_TAG 99f1d2a3ed414e518bb92debd770142f0d79f7b3)  # PEAKMOM 1.1.0
  FetchContent_MakeAvailable(peakmom)  # no CMakeLists.txt at its root: fetch only
  set(PM_B ${CMAKE_BINARY_DIR}/_deps/peakmom-kbuild)
  set(PM_I ${CMAKE_BINARY_DIR}/_deps/peakmom-inst)
  if(NOT EXISTS ${PM_I}/lib/cmake/peakmom/peakmomConfig.cmake)
    execute_process(COMMAND ${CMAKE_COMMAND} -S ${peakmom_SOURCE_DIR}/kernel -B ${PM_B} -G Ninja
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=${PM_I} -DCMAKE_INSTALL_LIBDIR=lib COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND ${CMAKE_COMMAND} --build ${PM_B} --target peakmom peakmom_mod COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND ${CMAKE_COMMAND} --install ${PM_B} COMMAND_ERROR_IS_FATAL ANY)
  endif()
  find_package(peakmom 1.1 REQUIRED PATHS ${PM_I} NO_DEFAULT_PATH)
endif()
message(STATUS "PEAKMOM ${peakmom_VERSION}: ${peakmom_DIR}")
