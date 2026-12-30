# PEAKMOM from deps/peakmom only: "make deps" puts the pinned commit there.
find_package(peakmom 1.1 QUIET PATHS ${PROJECT_SOURCE_DIR}/deps/peakmom NO_DEFAULT_PATH)
if(NOT peakmom_FOUND)
  message(FATAL_ERROR "No deps/peakmom in ${PROJECT_SOURCE_DIR}. "
                      "Run 'make deps' there, or set PEAKH2_PEAKMOM=OFF (no RWG kernel).")
endif()
message(STATUS "PEAKMOM ${peakmom_VERSION}: ${peakmom_DIR}")
