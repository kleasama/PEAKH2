# H2 matrix, RS-S LU, facade.
ph2_test(test_h2 PROCS 1 3 6)
ph2_test(test_rss PROCS 1 3 6)
# Passes only if the job ends with the message of the failed process.
foreach(c "build:bad entry" "residual:bad entry" "plain:unknown error" "size:Solver. .* rows, not ")
  string(REPLACE ":" ";" c "${c}")
  list(GET c 0 what)
  list(GET c 1 text)
  ph2_test(test_abort PROCS 3 ARG ${what})
  set_tests_properties(test_abort.${what}.p3t1 PROPERTIES TIMEOUT 30 PASS_REGULAR_EXPRESSION "peakh2: process 1: ${text}")
endforeach()
