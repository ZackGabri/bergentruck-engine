EXE = Bergentruck
LXE = bergentruck
VERSION = ???
TMPDIR := $(CURDIR)/target
PGODIR := $(TMPDIR)/pgo

ifeq ($(OS),Windows_NT)
	INF := win
	EXT := .exe
	RMFILE := del
	RMDIR := rmdir /s /q
	MKDIR := mkdir
	NAME := $(EXE).exe
	CLEAN_PGO = if exist "$(PGODIR)" rmdir /s /q "$(PGODIR)"
else
	INF := linux
	EXT :=
	RMFILE := rm -f
	RMDIR := rm -rf
	MKDIR := mkdir -p
	NAME := $(EXE)
	CLEAN_PGO = rm -rf "$(PGODIR)"
endif

# If rustup exists, use its toolchain for everything
# So that another Rust install on PATH (I'm looking at you apple and homebrew) can't get mixed in
RUSTUP_RUSTC := $(shell rustup which rustc)
ifneq ($(RUSTUP_RUSTC),)
	export RUSTC := $(RUSTUP_RUSTC)
	CARGO := rustup run $(firstword $(shell rustup show active-toolchain)) cargo
	INSTALL_TOOLS := rustup component add llvm-tools
else
	RUSTC := rustc
	CARGO := cargo
	INSTALL_TOOLS :=
	# without rustup, use the llvm-profdata on PATH
	PROFDATA ?= llvm-profdata
endif

HOST := $(shell "$(RUSTC)" --print host-tuple)
SYSROOT := $(shell "$(RUSTC)" --print sysroot)
TARGET ?= $(HOST)

PGOEXE := $(EXE)-PGO$(EXT)
PROFDATA ?= $(SYSROOT)/lib/rustlib/$(HOST)/bin/llvm-profdata$(EXT)

# $(call pgo,target-cpu,output-file)
define pgo
	: Debug
	$(RUSTC) -vV

	: Install llvm-profdata if it is missing
	$(INSTALL_TOOLS)

	: Clean any old PGO
	$(CLEAN_PGO)

	: Create the profiling data directory
	$(MKDIR) "$(PGODIR)/$(1)/raw"

	: Build a binary that can output profiling data
	$(CARGO) rustc -r --target $(TARGET) --target-dir "$(PGODIR)/$(1)/gen" --config "build.rustflags=['-Ctarget-cpu=$(1)','-Cprofile-generate=$(PGODIR)/$(1)/raw']" -- --emit link="$(PGODIR)/$(1)/$(PGOEXE)"

	: Run bench to generate some profiling data
	"$(PGODIR)/$(1)/$(PGOEXE)" bench 15

	: Merge all the raw profiling data together 
	"$(PROFDATA)" merge -o "$(PGODIR)/$(1)/merged.profdata" "$(PGODIR)/$(1)/raw/"

	: Build again using the new profiling data
	$(CARGO) rustc -r --target $(TARGET) --target-dir "$(PGODIR)/$(1)/use" --config "build.rustflags=['-Ctarget-cpu=$(1)','-Cprofile-use=$(PGODIR)/$(1)/merged.profdata']" -- --emit link="$(2)"
endef

openbench:
	rustup update beta
	rustup default beta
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
