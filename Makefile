# Qwen4-35B Prefer MI50 - build for AMD MI50 (gfx906)
HIPCC ?= hipcc
BIN   := qwen4-35b-prefer-mi50-bin

.PHONY: all clean
all: $(BIN)

$(BIN): $(wildcard src/*.hip src/*.inc src/*.h)
	$(HIPCC) -O2 -ffp-contract=off -std=c++17 -Isrc --offload-arch=gfx906 -Wno-unused-result -o $(BIN) src/q35e.hip

clean:
	rm -f $(BIN)
