# H2 matrix, RS-S LU, facade.
ph2_test(test_h2 PROCS 1 3 6)
ph2_test(test_rss PROCS 1 3 6)
# Passes only if the job ends with the message of the failed process.
ph2_test(test_abort PROCS 3)
set_tests_properties(test_abort.p3t1 PROPERTIES TIMEOUT 30 PASS_REGULAR_EXPRESSION "peakh2: process 1: bad entry")
