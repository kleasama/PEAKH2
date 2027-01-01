# Environment of all entries, with OMP_NUM_THREADS: 1 BLAS thread; idle threads leave their core to the others;
# Open MPI as root, on few cores, without binding.
set(env OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=passive OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
        OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_hwloc_base_binding_policy=none)

# ph2_test(<file> [PROCS 1 3 ...] [THREADS n] [ARG a]): 1 program, 1 ctest entry per process count.
function(ph2_test name)
  cmake_parse_arguments(T "" "THREADS;ARG" "PROCS" ${ARGN})
  if(NOT T_PROCS)
    set(T_PROCS 1)
  endif()
  if(NOT T_THREADS)
    set(T_THREADS 1)
  endif()
  if(NOT TARGET ${name})
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE peakh2)
    target_compile_options(${name} PRIVATE -Wall -Wextra)
  endif()
  foreach(p ${T_PROCS})
    set(id ${name}.p${p}t${T_THREADS})
    if(T_ARG)
      set(id ${name}.${T_ARG}.p${p}t${T_THREADS})
    endif()
    add_test(NAME ${id} COMMAND ${MPIEXEC_EXECUTABLE} ${PEAKH2_MPIEXEC_FLAGS} ${MPIEXEC_NUMPROC_FLAG} ${p}
             $<TARGET_FILE:${name}> ${T_ARG})
    math(EXPR cores "${p} * ${T_THREADS}")
    set_tests_properties(${id} PROPERTIES PROCESSORS ${cores} TIMEOUT 300
                         ENVIRONMENT "OMP_NUM_THREADS=${T_THREADS};${env}")
  endforeach()
endfunction()
set(PEAKH2_MPIEXEC_FLAGS "" CACHE STRING "Extra mpiexec options")

# All suites.  test_solver is the contract, the others follow the modules of src/.
ph2_test(test_solver PROCS 1 2 3 5)
ph2_test(test_solver PROCS 1 2 THREADS 2)
ph2_test(test_dense)
ph2_test(test_dense THREADS 3)
ph2_test(test_tree)
ph2_test(test_tree THREADS 3)
ph2_test(test_comm PROCS 1 2 3 5 9)
ph2_test(test_pivot)
ph2_test(test_pivot THREADS 3)
ph2_test(test_root PROCS 1 2 3 4)
ph2_test(test_root THREADS 2)  # OpenBLAS keeps to 1 thread if the program starts with 1
ph2_test(test_kernel)
if(PEAKH2_PEAKMOM)
  ph2_test(test_rwg)
  if(PEAKH2_MARCH)  # as the library: Lanes and wide_lanes() depend on it
    target_compile_options(test_rwg PRIVATE -march=${PEAKH2_MARCH})
  endif()
endif()
ph2_test(test_h2 PROCS 1 3 6)
ph2_test(test_h2 THREADS 3)  # all cases with 3 threads, but not the 2 spheres
ph2_test(test_rss PROCS 1 3 6)
ph2_test(test_rss THREADS 4)
ph2_test(test_loops PROCS 3)  # 3: also the loops over messages
ph2_test(test_clock)          # of bench/
# Passes only if the job ends with the message of the failed process.  TIMEOUT is below the alarm of test_abort:
# ctest ignores the exit code, so a job that hangs and ends by the alarm would pass.
function(ph2_abort_test fault text)
  ph2_test(test_abort PROCS 3 ARG ${fault})
  set_tests_properties(test_abort.${fault}.p3t1 PROPERTIES TIMEOUT 15
    PASS_REGULAR_EXPRESSION "peakh2: process 1: ${text}")
endfunction()
ph2_abort_test(build "bad entry")
ph2_abort_test(residual "bad entry")
ph2_abort_test(plain "unknown error")
if(NOT PEAKH2_SANITIZE)  # the address sanitizer ends the process if there is no memory
  ph2_abort_test(factor "std..bad_alloc")
  ph2_abort_test(apply "std..bad_alloc")
  ph2_abort_test(solve "std..bad_alloc")
  ph2_abort_test(constructor "std..bad_alloc")
  set_tests_properties(test_abort.constructor.p3t1 PROPERTIES
    PASS_REGULAR_EXPRESSION "all processes: process 1: std..bad_alloc")
endif()
# A suite that is not in the list is not built, and nobody sees it without this check.
file(GLOB files test_*.cpp)
if(NOT PEAKH2_PEAKMOM)
  list(FILTER files EXCLUDE REGEX test_rwg)
endif()
foreach(f ${files})
  cmake_path(GET f STEM name)
  if(NOT TARGET ${name})
    message(FATAL_ERROR "tests/${name}.cpp has no ph2_test entry")
  endif()
endforeach()

# Benchmark programs: a text in the output, or a check with several runs.
# With a PASS expression ctest ignores the exit code: the shell prints it, and FAIL finds a fault after the output.
function(ph2_bench_test name result)
  add_test(NAME ${name} COMMAND sh -c "\"$@\"; echo exit code $?" sh
    ${MPIEXEC_EXECUTABLE} ${PEAKH2_MPIEXEC_FLAGS} ${MPIEXEC_NUMPROC_FLAG} 1 ${ARGN})
  set_tests_properties(${name} PROPERTIES PASS_REGULAR_EXPRESSION "${result}" TIMEOUT 30
    FAIL_REGULAR_EXPRESSION "exit code [^0]"
    ENVIRONMENT "OMP_NUM_THREADS=1;${env}")
endfunction()
function(ph2_bench_error name text)  # the program must end with an error
  ph2_bench_test(${name} "${text}" ${ARGN})
  set_tests_properties(${name} PROPERTIES FAIL_REGULAR_EXPRESSION "exit code 0")
endfunction()
if(PEAKH2_BENCH)
  # 2 leaves; the largest int does not stop the powers of 2, nor the order of the pairs.
  ph2_bench_test(ph2_replay.no_far_field
                 "\"P\":1,\"t\":2147483647,.*\"P\":2,\"t\":2147483647,.*\"msgs_factor\":2,\"msgs_solve\":2}"
                 $<TARGET_FILE:ph2_replay> n 60 nleaf 50 pmax 2147483647 threads 2147483647)
  set(large "[1-9][0-9][0-9][0-9][0-9][0-9]")  # above 10^5
  set(c1 "\"c1\":[1-9][0-9]?[0-9]?[0-9]?}")  # rate of K1, about 130
  # Key n_root: 75; 40 for the default k 1.  1 s for each byte: large time of the LU.
  ph2_bench_test(ph2_replay.case
    "\"N\":578,\"k\":15,\"eps\":0.001,.*_root\":7[0-9],.*${c1}.*\"P\":2,.*_factor\":${large}.*\"MB_msg_build\":[1-9]"
    $<TARGET_FILE:ph2_replay> case plates n 600 k 15 eps 1e-3 beta 1)
  # No far field, free entries and messages: the build is only tree, lists and owner map, not divided by P.
  ph2_bench_test(ph2_replay.tree "\"P\":2,\"t\":1,\"t_build\":[0-9.]*[1-9][0-9]*,.*\"speedup_build\":1[.]00"
    $<TARGET_FILE:ph2_replay> n 2000 eta 0.01 pmax 2 entry 1e-15 alpha 0 beta 0)
  # The pairs P x t, first the least P t.  1 s for each entry and free messages: the speedups of build and solve are
  # those of the work, equal on each machine (3.95, 2.68); LU: 3.0.
  set(speedups "\"speedup_build\":3[.]9[0-9],\"speedup_factor\":[23][.][0-9]+,\"speedup_solve\":2[.]6")
  ph2_bench_test(ph2_replay.pairs
    "\"P\":1,\"t\":1,.*\"P\":1,\"t\":2,.*\"P\":2,\"t\":1,.*\"P\":2,\"t\":2,.*${speedups}"
    $<TARGET_FILE:ph2_replay> n 2000 k 5 nleaf 50 pmax 2 threads 2 entry 1 alpha 0 beta 0)
  # 1 s for each message and each entry: with 4 processes the messages need 428 s in the LU, 195 s in the solve.
  ph2_bench_test(ph2_replay.machine
    "\"P\":4,\"t\":1,\"t_build\":${large}[.][0-9]+,\"t_factor\":42[89][.][0-9]+,\"t_solve\":195[.]"
    $<TARGET_FILE:ph2_replay> n 2000 k 5 nleaf 50 pmax 4 entry 1 alpha 1)
  ph2_bench_test(ph2_run.error "\"error\":[1-9].[0-9]*e-0[5-9],.*\"condition\":1[.][0-9]e[+]00"
                 $<TARGET_FILE:ph2_run> n 600 dense 1)
  ph2_bench_error(ph2_run.wrong_option "unknown option foo" $<TARGET_FILE:ph2_run> foo 1)
  ph2_bench_error(ph2_run.not_a_number "alpha 0,5: not a number" $<TARGET_FILE:ph2_run> alpha 0,5)
  ph2_bench_error(ph2_run.fault "ph2_run: process 1: unknown case foo"
                  $<TARGET_FILE:ph2_run> n 600 : ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:ph2_run> case foo)
  # x = 2 + 0 i: FNV-1a of the 16 bytes by another program.
  ph2_bench_test(ph2_run.hash "\"x_hash\":\"62b5771e87bce925\"" $<TARGET_FILE:ph2_run> n 1 equilibrate 0)
  set(checks ph2_run.wrong_values ph2_run.every_option ph2_run.same_hash ph2_run.savings ph2_replay.model
             ph2_blocks.figure)
  if(PEAKH2_PEAKMOM)
    list(APPEND checks ph2_run.open_plate ph2_run.rwg_hash ph2_run.rwg_savings)
  endif()
  foreach(id ${checks})
    string(REGEX REPLACE ".*[.]" "" check ${id})
    add_test(NAME ${id} COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/check.sh ${check} $<TARGET_FILE:ph2_run>
             ${MPIEXEC_EXECUTABLE} ${PEAKH2_MPIEXEC_FLAGS} ${MPIEXEC_NUMPROC_FLAG})
    set_tests_properties(${id} PROPERTIES PROCESSORS 4 TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=1;${env}")
  endforeach()
endif()
if(PEAKH2_BENCH AND PEAKH2_PEAKMOM)
  # Key mie: 3.69e-02 for the default alpha 0.5, 3.15e-02 for alpha 1.
  ph2_bench_test(ph2_run.mie "\"mie\":3\\.[67][0-9]*e-02" $<TARGET_FILE:ph2_run> case rwg n 4 k 2)
  ph2_bench_test(ph2_run.alpha "\"mie\":3\\.[12][0-9]*e-02" $<TARGET_FILE:ph2_run> case rwg n 4 k 2 alpha 1)
  ph2_bench_test(ph2_run.negative_k "\"mie\":-1" $<TARGET_FILE:ph2_run> case rwg n 2 k -1)  # no Mie series
  ph2_bench_test(ph2_run.cube "\"N\":648,.*\"error\":[1-9].[0-9]*e-0[5-9]"
                 $<TARGET_FILE:ph2_run> case rwg_cube n 6 k 3 dense 1)
  # Unit sphere, 180 triangles.  Back scatter of the Mie series: 10.58 dBsm for k 1, 2.14 dBsm for k 3.
  set(sphere ${PROJECT_SOURCE_DIR}/examples/sphere.off)
  ph2_bench_test(ph2_scatter.mie "edge 0\\.066 .* 180 +10\\.[3-8]" $<TARGET_FILE:ph2_scatter> ${sphere} 1)
  ph2_bench_test(ph2_scatter.arguments "edge 0\\.197 .*N 270, eps 0\\.001,.* 180 +(1\\.9|2\\.[0-2])"
                 $<TARGET_FILE:ph2_scatter> ${sphere} 3 1 1e-3)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/inward.off  # tetrahedron
       "OFF\n4 4 0\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 1 2\n3 0 3 1\n3 0 2 3\n3 1 3 2\n")
  ph2_bench_error(ph2_scatter.inward "triangle 0 has inward normals" $<TARGET_FILE:ph2_scatter> inward.off 1)
  ph2_bench_error(ph2_scatter.wrong_k "k -1: not above 0" $<TARGET_FILE:ph2_scatter> ${sphere} -1)
  ph2_bench_error(ph2_scatter.no_file "no.off: cannot open" $<TARGET_FILE:ph2_scatter> no.off 1)
endif()
