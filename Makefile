CC      = clang
CFLAGS  = -x objective-c -fobjc-arc -O3 -Wall -Wextra
LIBS    = -framework Metal -framework Foundation -lm
MODEL   = Ternary-Bonsai-2-2B-PTQ1_0.gguf
HF_DIR  = $(HOME)/huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf
BUNDLE  = io.github.leok7v.bonsai.metal
APP     = tmp/ios/Build/Products/Release-iphoneos/Bonsai.app
DEVICE ?= $(shell xcrun devicectl list devices | \
            grep -E 'connected|available \(paired\)' | \
            grep -oE '[0-9A-F]{8}-[0-9A-F]{16}' | head -1)
IDLE   ?= 0
DEPTHS ?= 0

all: bonsai bonsai.metallib bonsai4.metallib

bonsai.metallib: bonsai.metal
	xcrun -sdk macosx metal -O2 -o $@ $<

bonsai4.metallib: bonsai4.metal bonsai.metal
	-xcrun -sdk macosx metal -std=metal4.0 -O2 -o $@ $< || \
	    echo "no Metal 4: the simdgroup prefill runs"

bonsai: bonsai.c bonsai.h bonsai.metallib bonsai4.metallib
	$(CC) $(CFLAGS) -o $@ bonsai.c $(LIBS)

$(MODEL):
	@if [ -f "$(HF_DIR)/$@" ]; then ln -f "$(HF_DIR)/$@" $@; \
	else curl -fL --retry 5 -C - -o $@ \
	    https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf/resolve/main/$@; fi

bonsai-app: bonsai.swift bonsai.c bonsai.h bonsai.metallib bonsai4.metallib
	mkdir -p tmp
	$(CC) $(CFLAGS) -DNO_MAIN -c -o tmp/bonsai.o bonsai.c
	swiftc -O -swift-version 5 -parse-as-library -import-objc-header \
	    bonsai.h bonsai.swift tmp/bonsai.o -o $@ $(LIBS)

tests: tests.c words.h bonsai.c bonsai.h bonsai.metallib bonsai4.metallib
	$(CC) $(CFLAGS) -o $@ tests.c $(LIBS)

test: tests $(MODEL)
	mkdir -p tmp
	./tests $(MODEL)

test-full: tests $(MODEL)
	mkdir -p tmp
	./tests $(MODEL) --full

check: bonsai $(MODEL)
	./bonsai $(MODEL) --prompt "2+2=" | grep -q '4'
	./bonsai $(MODEL) --prompt "What is the capital of France?" | grep -q Paris
	@echo "check: pass"

bench-cli: bonsai $(MODEL)
	./bonsai $(MODEL) --bench --depth $(DEPTHS) --rounds 3

mac: bonsai-app $(MODEL)
	./bonsai-app

xcode: $(MODEL)
	xcodegen generate --quiet

install: bonsai.c bonsai.h bonsai.metal bonsai4.metal bonsai.swift project.yml $(MODEL)
	xcodegen generate --quiet
	xcodebuild -project Bonsai.xcodeproj -scheme Bonsai \
	    -configuration Release -destination generic/platform=iOS \
	    -derivedDataPath tmp/ios -allowProvisioningUpdates -quiet build
	xcrun devicectl device install app --device $(DEVICE) $(APP)

ios: install
	xcrun devicectl device process launch --device $(DEVICE) \
	    --terminate-existing $(BUNDLE)

bench: install
	xcrun devicectl device process launch --device $(DEVICE) --console \
	    --terminate-existing $(BUNDLE) --bench $(IDLE) $(DEPTHS)

clean:
	rm -rf bonsai bonsai-app tests bonsai.metallib bonsai4.metallib Bonsai.xcodeproj tmp

.PHONY: all test test-full check ladder mac xcode install ios bench clean
