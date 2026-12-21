EXE = Bergentruck
LXE = bergentruck
VERSION = ???
TMPDIR := $(CURDIR)/target
PGODIR := $(TMPDIR)/pgo

TARGET ?= $(shell rustc --print host-tuple)
LIBDIR := $(shell rustc --print target-libdir)
SYSROOT := $(shell rustc --print sysroot)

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

PGOEXE := $(EXE)-PGO$(EXT)
PROFDATA ?= $(SYSROOT)/lib/rustlib/$(TARGET)/bin/llvm-profdata$(EXT)

ifeq ($(OS),Windows_NT)
    CLEAN_PGO = if exist "$(PGODIR)" rmdir /s /q "$(PGODIR)"
else
    CLEAN_PGO = rm -rf "$(PGODIR)"
endif

# $(call pgo,target-cpu,output-file)
define pgo
	: Run install command in case llvm-profdata is not already installed
	rustup component add llvm-tools

	: Debug data
	which rustc
	which cargo
	which llvm-profdata
	rustc --print sysroot
	rustc -vV
	rustup which rustc
	rustup show active-toolchain
	llvm-profdata --version

	: Clean any old PGO
	$(CLEAN_PGO)

	: Create the profiling data directory
	$(MKDIR) "$(PGODIR)/$(1)/raw"

	: Build a binary that can output profiling data
 	cargo rustc -r --target $(TARGET) --target-dir "$(PGODIR)/$(1)/gen" --config "build.rustflags=['-Ctarget-cpu=$(1)','-Cprofile-generate=$(PGODIR)/$(1)/raw']" -- --emit link="$(PGODIR)/$(1)/$(PGOEXE)"
	
	: Run bench to generate some profiling data
	"$(PGODIR)/$(1)/$(PGOEXE)" bench

	: Merge all the raw profiling data together 
 	"$(PROFDATA)" merge -o "$(PGODIR)/$(1)/merged.profdata" "$(PGODIR)/$(1)/raw/"

	: Build again using the new profiling data
 	cargo rustc -r --target $(TARGET) --target-dir "$(PGODIR)/$(1)/use" --config "build.rustflags=['-Ctarget-cpu=$(1)','-Cprofile-use=$(PGODIR)/$(1)/merged.profdata'$(CRT)]" -- --emit link="$(2)"
endef

openbench:
	$(call pgo,native,$(NAME))

# openbench:
# 	cargo rustc -r -- -C target-cpu=native --emit link=$(NAME)

release-builds:
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64']" -- --emit link="$(TMPDIR)/$(EXE)-x86_64$(EXT)"
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64-v2']" -- --emit link="$(TMPDIR)/$(EXE)-sse4_2$(EXT)"
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64-v3']" -- --emit link="$(TMPDIR)/$(EXE)-avx2$(EXT)"
	cargo rustc -r --config "build.rustflags=['-C', 'target-cpu=x86-64-v4']" -- --emit link="$(TMPDIR)/$(EXE)-avx512$(EXT)"

tmp-dir:
	$(MKDIR) $(TMPDIR)

bench: openbench
	"$(CURDIR)/$(NAME)" bench
