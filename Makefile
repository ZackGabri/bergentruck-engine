EXE = Bergentruck
LXE = bergentruck
VERSION = ???
TMPDIR := $(CURDIR)/target

ifeq ($(OS),Windows_NT)
    INF := win
    EXT := .exe
    RMFILE := del
    RMDIR := rmdir /s /q
    MKDIR := mkdir
    NAME := $(EXE).exe
else
    INF := linux
    EXT :=
    RMFILE := rm -f
    RMDIR := rm -rf
    MKDIR := mkdir -p
    NAME := $(EXE)
endif

openbench:
	cargo rustc -r -- -C target-cpu=native --emit link=$(NAME)

release-builds:
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64']" -- --emit link="$(TMPDIR)/$(EXE)-x86_64$(EXT)"
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64-v2']" -- --emit link="$(TMPDIR)/$(EXE)-sse4_2$(EXT)"
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64-v3']" -- --emit link="$(TMPDIR)/$(EXE)-avx2$(EXT)"
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64-v4']" -- --emit link="$(TMPDIR)/$(EXE)-avx512$(EXT)"

tmp-dir:
	$(MKDIR) $(TMPDIR)

bench:
	cargo rustc --release -- -C target-cpu=native --emit link=$(NAME)
	target/release/$(NAME) bench