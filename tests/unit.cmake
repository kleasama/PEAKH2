# Unit suites of the low modules.
ph2_test(test_dense)
ph2_test(test_dense THREADS 3)
ph2_test(test_tree)
ph2_test(test_comm PROCS 1 2 3 5 9)
ph2_test(test_root PROCS 1 2 3 4)
ph2_test(test_kernel)
