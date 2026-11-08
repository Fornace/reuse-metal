CXX       := clang++
METALCPP  ?= third_party/metal-cpp
CXXFLAGS  ?= -std=c++20 -O3 -Wall -Wextra -Wno-unused-parameter
CPPFLAGS  := -isystem $(METALCPP) -Isrc -Ihost
LDLIBS    := -framework Metal -framework Foundation -framework QuartzCore -framework Accelerate
METAL     := xcrun -sdk macosx metal
METALLIB  := xcrun -sdk macosx metallib
MTLFLAGS  ?= -std=metal4.1 -O3 -Isrc

KERNELS   := $(filter-out kernels/bench_%.metal,$(wildcard kernels/*.metal))
SRC       := $(wildcard src/*.cpp) host/gpu.cpp host/safetensors.cpp host/wav.cpp
OBJ       := $(SRC:%.cpp=build/obj/%.o)

all: build/reuse build/reuse.metallib

build/obj/%.o: %.cpp $(wildcard src/*.h host/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/air/%.air: kernels/%.metal $(wildcard kernels/*.h)
	@mkdir -p $(@D)
	$(METAL) $(MTLFLAGS) -c $< -o $@

build/reuse.metallib: $(KERNELS:kernels/%.metal=build/air/%.air)
	$(METALLIB) $^ -o $@

build/reuse: $(filter-out build/obj/src/main.o,$(OBJ)) build/obj/src/main.o
	$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o $@

build/obj/tools/%.o: tools/%.cpp $(wildcard src/*.h host/*.h)
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

clean:
	rm -rf build
