PYTHON ?= python3
.PHONY: all planner
all: ../host_vote.so planner
../host_vote.so: host_vote.c
	$(CC) -O2 -Wall -Wextra -Werror -std=c11 -pthread -fPIC -shared -o $@ $<
planner:
	$(PYTHON) setup.py build_ext --force --build-lib ..
