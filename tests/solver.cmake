# H2 matrix, RS-S LU, facade.
ph2_test(test_h2 PROCS 1 3 6)
ph2_test(test_h2 THREADS 3)  # all cases with 3 threads, but not the 2 spheres
ph2_test(test_rss PROCS 1 3 6)
# Passes only if the job ends with the message of the failed process.  TIMEOUT is below the alarm of test_abort:
# ctest ignores the exit code, so a job that hangs and ends by the alarm would pass.
set(faults "build:bad entry" "residual:bad entry" "plain:unknown error")
if(NOT PEAKH2_SANITIZE)  # the address sanitizer ends the process if there is no memory
  list(APPEND faults "memory:std..bad_alloc")
endif()
foreach(c ${faults})
  string(REPLACE ":" ";" c "${c}")
  list(GET c 0 what)
  list(GET c 1 text)
  ph2_test(test_abort PROCS 3 ARG ${what})
  set_tests_properties(test_abort.${what}.p3t1 PROPERTIES TIMEOUT 15
    PASS_REGULAR_EXPRESSION "peakh2: process 1: ${text}")
endforeach()
