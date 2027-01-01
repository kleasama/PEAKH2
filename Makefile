# deps       PEAKMOM at the pinned commit -> deps/peakmom (PEAKMOM=<url or local clone>)
# build test configure, build, all suites (PRESET release | coverage | asan)
# ci         all that the CI does: graph, build without PEAKMOM, suites on 1 or 2 cores, checks of the programs
# coverage   line coverage of src/ >= 95 % -> reports/coverage.md
# asan       all suites with address and undefined-behaviour checks
# tsan       races between 4 threads in 1 run of build, LU and solve (clang)
# bench      strong scaling and replay model -> reports/ (CASE, N, K, EPS; RUNS: pairs P x t; REPEAT)
# docs       docs/peakh2.pdf; fails on an undefined label
# graph lint knowledge graph check and its tests; ruff, lines above 120 characters
# gates      all that must pass before a push: graph, lint, build, test, coverage
# D: root of the build trees.  JOBS: parallel jobs.
D ?= build
JOBS ?= $(shell nproc)
PRESET ?= release
MPIRUN ?= mpirun --oversubscribe --bind-to none
PY ?= python3
CASE ?= ellipsoid
N ?= 8000
K ?= 5
EPS ?= 1e-4
RUNS ?= 1x1 1x2 2x1 1x4 2x2 4x1
REPEAT ?= 3
B := $(D)/$(PRESET)
PEAKMOM ?= https://github.com/kleasama/peakmom
# PEAKMOM 1.1.0 of 2026-12-30. The name of the stamp holds the commit: a new pin installs again.
PIN := 6224ee379d6898b6ab38f51671d2646f5525f62f
STAMP := deps/peakmom/$(PIN)
SHELL := bash
.SHELLFLAGS := -eo pipefail -c
export OMPI_ALLOW_RUN_AS_ROOT := 1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM := 1

.PHONY: deps build test ci coverage asan tsan bench docs graph lint gates clean
# "make build test" is a sequence; JOBS gives the parallel work.
.NOTPARALLEL:

deps: $(STAMP)
$(STAMP):
	rm -rf deps/src
	git clone -q $(PEAKMOM) deps/src
	git -C deps/src checkout -q $(PIN)
	cmake -S deps/src/kernel -B deps/src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
	  -DCMAKE_INSTALL_PREFIX=$(CURDIR)/deps/peakmom -DCMAKE_INSTALL_LIBDIR=lib
	cmake --build deps/src/build -j $(JOBS) --target peakmom peakmom_mod
	rm -rf deps/peakmom
	cmake --install deps/src/build
	touch $@

# A build tree with PEAKH2_PEAKMOM=OFF needs no PEAKMOM.
build: $(if $(shell grep -s PEAKH2_PEAKMOM:BOOL=OFF $(B)/CMakeCache.txt),,$(STAMP))
	cmake --preset $(PRESET) -B $(B)
	cmake --build $(B) -j $(JOBS)

test:
	ctest --test-dir $(B) --output-on-failure --no-tests=error -j $(JOBS)

ci: graph
	cmake --preset release -B $(D)/ci -DPEAKH2_PEAKMOM=OFF
	cmake --build $(D)/ci -j $(JOBS)
	ctest --test-dir $(D)/ci --output-on-failure --no-tests=error -j $(JOBS) -R '^ph2_|\.p(1t1|1t2|2t1)$$'

coverage: | reports
	find $(D)/coverage -name '*.gcda' -delete 2>/dev/null || true
	$(MAKE) build test PRESET=coverage
	$(PY) scripts/coverage.py $(D)/coverage 95 | tee reports/coverage.md

# The leak check is off: Open MPI keeps memory at exit.
asan:
	ASAN_OPTIONS=detect_leaks=0 $(MAKE) build test PRESET=asan

# libarcher tells the sanitizer the order of OpenMP tasks.  It sees no memory accesses of BLAS.
# setarch: the sanitizer of clang 18 needs fixed addresses; PMIX: then Open MPI cannot use its shared memory.
tsan:
	cmake --preset tsan -B $(D)/tsan
	cmake --build $(D)/tsan -j $(JOBS) --target ph2_run
	OMP_NUM_THREADS=4 OMP_TOOL_LIBRARIES=$$(clang++ -print-file-name=libarcher.so) \
	  TSAN_OPTIONS=ignore_noninstrumented_modules=1 PMIX_MCA_gds=hash \
	  setarch -R $(D)/tsan/ph2_run n 1500 k 5 eps 1e-3 nrhs 2

# The pairs P x t alternate: a change of the machine speed falls on all of them.
bench: PROBLEM := case $(CASE) n $(N) k $(K) eps $(EPS)
bench: ADD_COMMIT = sed 's/^{/&"commit":"$(shell git describe --always --dirty)",/'
bench: build | reports
	for i in $$(seq $(REPEAT)); do for r in $(RUNS); do \
	  OMP_NUM_THREADS=$${r#*x} $(MPIRUN) -n $${r%x*} $(B)/ph2_run $(PROBLEM); \
	done; done | $(ADD_COMMIT) > reports/bench.jsonl
	$(PY) scripts/show.py commit,N,P,t,t_build,t_factor,t_solve,residual,MB_peak_max,MB_msg_factor < reports/bench.jsonl
	OMP_NUM_THREADS=1 $(MPIRUN) -n 1 $(B)/ph2_replay $(PROBLEM) | $(ADD_COMMIT) > reports/replay.jsonl
	$(PY) scripts/show.py model,P,t,t_build,t_factor,t_solve,speedup_build,speedup_factor,speedup_solve < reports/replay.jsonl

docs:
	cd docs && latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=build peakh2.tex
	! grep -E 'LaTeX Warning: (Reference|Citation|Label|There were (undefined|multiply))' docs/build/peakh2.log
	cp docs/build/peakh2.pdf docs/peakh2.pdf

graph:
	$(PY) kg/check.py
	cd kg && $(PY) -m unittest -q

lint:
	ruff check .
	! grep -nE '^.{121}' CMakeLists.txt cmake/* src/* bench/* tests/* examples/* scripts/*

gates: graph lint build test coverage

clean:
	rm -rf $(D) docs/build docs/peakh2.pdf reports .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

reports:
	mkdir -p $@
