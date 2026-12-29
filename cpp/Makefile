CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -Wall -Wextra -Wno-psabi
all: tickforge libswarm.so
tickforge: tickforge.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lisal
libswarm.so: swarm.cpp
	$(CXX) $(CXXFLAGS) -ffast-math -fPIC -shared $< -o $@ -lpthread
clean:
	rm -f tickforge libswarm.so
.PHONY: all clean
